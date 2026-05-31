### Things to note 
# The script compares three methods: a naive single-process baseline, 
# a centralized all-reduce using remote functions, 
# and a ring all-reduce using async workers.
# Secondary ref: https://blog.dailydoseofds.com/p/all-reduce-and-ring-reduce-for-model
# Using ray only to create processes: https://docs.ray.io/en/latest/index.html


import ray #Note: Only to create processes.
import time
import asyncio #For Ring-All reduce method to avoid deadlocks by allowing the worker to process incoming messages while waiting for training to complete
import argparse
import json
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim #To use SGD
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from lenet_model import LeNet5 #Implementation is taken from the previous assignments


num_workers = 4  # number of parallel workers


def evaluate_accuracy(model_state_dict, test_loader):
    # A simple function to evaluate test accuracy given a model state dict and test data loader
    
    model = LeNet5()
    model.load_state_dict(model_state_dict) #Trained model weights are passed in as a state dict; we load them into a fresh model instance for evaluation
    model.eval()
    correct = total = 0
    with torch.no_grad(): #So that no gradients are computed during evaluation, which saves memory and speeds up inference
        for images, labels in test_loader:
            preds = model(images).argmax(dim=1) #Get the predicted class by taking the argmax of the model's output logits
            correct += (preds == labels).sum().item() #Count how many predictions match the true labels
            total += labels.size(0)
    return 100.0 * correct / total #Easy way to calculate accuracy


def write_flat_grad_into_model(model, flat_avg_grad):
    # param1 with shape (3,1) and
    # param2 with shape (3,1)
    # Let’s say the averaged gradient (flat_avg_grad) is a 1D tensor:
    # The function will
    # Assign param1.grad = tensor([1.1, 2.2, 3.3]) (first 3 values, reshaped to param1’s shape)
    # Assign param2.grad = tensor([3.3, 4.4, 5.5]) (next 3 values, reshaped to param2’s shape)
    offset = 0
    for param in model.parameters():
        n = param.numel() #Number of elements in the parameter tensor (e.g., for a weight matrix of shape (10, 5), numel() would return 50)
        param.grad = flat_avg_grad[offset : offset + n].view(param.shape).clone() #We take a slice of the flat average gradient corresponding to the current parameter, reshape it to match the parameter's shape, and assign it to param.grad
        offset += n


##### METHOD 1 - NAIVE SINGLE PROCESS TRAINING (BASELINE) - Already done in previous assignments #####
def train_naive(all_images, all_labels, init_state_dict, num_epochs, test_loader):
    #Train LeNet-5 on the full dataset in a single process (no distribution)
    # Returns a dict with keys: 'losses' (list of epoch losses), 'acc' (final test accuracy), 'time' (total training time), 'state_dict' (final model weights)
    model = LeNet5()
    model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(all_images, all_labels), batch_size=len(all_images), shuffle=False
    )

    epoch_losses = []
    t_start = time.perf_counter()

    for _ in range(num_epochs):
        model.train()
        optimizer.zero_grad() #Why? Because we need to clear the gradients from the previous iteration before computing new ones. In PyTorch, gradients accumulate by default, so if we didn't call zero_grad(), the new gradients would be added to the old ones, which would lead to incorrect updates. By calling optimizer.zero_grad(), we ensure that each training step ntarts with a clean slate for gradient computation.
        x, y = next(iter(loader))
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())

    elapsed = time.perf_counter() - t_start
    accuracy = evaluate_accuracy(model.state_dict(), test_loader)

    return {
        "losses": epoch_losses,
        "acc": accuracy,
        "time": elapsed,
        "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
    }


# Method 2 - All-Reduce with async workers
#
# Every worker communicates directly with every other worker (full mesh).
# There is no central server and no ring; instead, each worker broadcasts its
# gradient to all N-1 workers and waits to receive gradients from all of them.
#
# Algorithm:
#   1. Each worker runs forward + backward passes on its data shard and flattens its gradient.
#   2. Each worker sends its flat gradient to every other worker simultaneously.
#   3. Each worker waits until it has received gradients from all N-1 workers.
#   4. Each worker averages all N gradients (its own plus the N-1 received) locally.
#   5. Each worker applies the averaged gradient and steps its optimizer independently.
#
# Communication pattern:
#   - Total messages sent per epoch:  N * (N-1)  (every worker sends to every other)
#   - Each worker sends N-1 full gradient vectors and receives N-1 full gradient vectors.
#   - This is bandwidth-inefficient compared to ring all-reduce, which splits the gradient
#     into chunks and passes them incrementally.
#
# Why async workers?
#   Same reason as ring all-reduce: receive_gradient() must be able to run while
#   train_one_epoch() is suspended on "await inbox.get()", otherwise the inbox fills
#   up and the worker deadlocks waiting for itself to drain it.


@ray.remote  # @ray.remote turns this class into a worker: each instance runs in its own isolated process, allowing true parallel execution across CPU cores without Python's GIL getting in the way
class AllReduceWorker:
    # Async worker that participates in all-to-all (mesh) all-reduce training.

    def __init__(self, process_idx, num_workers, init_state_dict, worker_images, worker_labels):
        self.process_idx = process_idx
        self.num_workers = num_workers
        self.gradient_queue = asyncio.Queue()  # receives full flat gradients from all workers

        # Local model replica - initialized to the same weights as every other worker
        self.model = LeNet5()
        self.model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        self.criterion = nn.CrossEntropyLoss()

        self.worker_images = worker_images  # this worker's slice of the dataset
        self.worker_labels = worker_labels
        self.workers = None  # list of all other worker worker handles, set via set_workers()

    def set_workers(self, worker_handles):
        # We cannot pass worker handles at __init__ time because the other workers may not exist yet
        # when this worker is being created. set_workers() is called after all workers are created,
        # so by then we have valid handles to all of them.
        self.workers = worker_handles

    async def receive_gradient(self, grad):
        # Called by any worker to deliver its flat gradient.
        # Because this is async, the event loop processes these while train_one_epoch() waits.
        await self.gradient_queue.put(grad)

    async def train_one_epoch(self):
        # One full training epoch using all-to-all all-reduce for gradient synchronization.
        # Returns the scalar local loss; the driver averages these across workers for logging.

        # 1. Forward pass and backward pass on this worker's data shard
        self.optimizer.zero_grad()
        output = self.model(self.worker_images)
        loss = self.criterion(output, self.worker_labels)
        loss.backward()
        local_loss = loss.item()

        # 2. Flatten all parameter gradients into a single 1-D tensor.
        # Why flatten? The model has many parameter tensors of different shapes (conv weights, biases, etc.).
        # Concatenating them into one flat vector lets us send a single tensor per message instead of
        # a list of differently-shaped tensors, and makes averaging straightforward with torch.stack.
        # Why clone? p.grad is a view into the model's internal gradient storage. Without clone(),
        # if the model zeroes or overwrites gradients later (e.g. on the next step), the tensor we sent
        # would silently change. clone() creates an independent copy that is safe to pass across workers.
        flat_grad = torch.cat([p.grad.reshape(-1).clone() for p in self.model.parameters()])

        # 3. Send this worker's full gradient to every other worker simultaneously (non-blocking).
        # We clone again here before each send because Ray serializes the tensor when it crosses
        # worker boundaries; cloning ensures each worker gets its own independent copy.
        for worker in self.workers:
            worker.receive_gradient.remote(flat_grad.clone())

        # 4. Wait to receive full gradients from all N-1 workers
        received_grads = [flat_grad]  # start with own gradient
        for _ in range(self.num_workers - 1):
            incoming = await self.gradient_queue.get()
            received_grads.append(incoming)

        # 5. Average all N gradients locally (own + N-1 workers)
        avg_grad = torch.stack(received_grads).mean(dim=0)

        # 6. Write averaged gradient back into model parameters and take optimizer step.
        # We iterate over parameters in the same order we flattened them, using an offset
        # to correctly slice each parameter's chunk out of avg_grad.
        # numel() returns the total number of scalar elements in a tensor regardless of shape,
        # so for a conv layer weight of shape (32, 1, 5, 5) numel() = 800.
        # clone() on the slice prevents param.grad from being a view into avg_grad; without it,
        # subsequent operations on avg_grad could corrupt the gradient before the optimizer reads it.
        offset = 0
        for param in self.model.parameters():
            n = param.numel()  # total elements in this parameter (e.g. 800 for a 32x1x5x5 conv weight)
            param.grad = avg_grad[offset : offset + n].view(param.shape).clone()
            offset += n
        self.optimizer.step()

        return local_loss

    def get_model_state(self):
        # Return model weights; called by driver after training to measure accuracy.
        return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}


def train_all_reduce_mesh(worker_shards, init_state_dict, num_epochs, test_loader):
    # Driver for all-to-all all-reduce.
    # Creates num_workers async workers, connects every worker to every other worker,
    # then runs num_epochs rounds of fully-parallel training.

    # Create one async worker per worker process_idx
    workers = [
        AllReduceWorker.remote(
            process_idx,
            num_workers,
            init_state_dict,
            worker_shards[process_idx][0],  # images for this worker's shard
            worker_shards[process_idx][1],  # labels for this worker's shard
        )
        for process_idx in range(num_workers)
    ]

    # Give each worker handles to all other workers (everyone except itself)
    for process_idx in range(num_workers):
        peers = [workers[r] for r in range(num_workers) if r != process_idx]  #peers is a temporary list; overwriting workers would shrink it each iteration and cause an IndexError on the next pass
        ray.get(workers[process_idx].set_workers.remote(peers))

    epoch_losses = []
    t_start = time.perf_counter()

    for _ in range(num_epochs):
        # All workers train concurrently; all-to-all communication happens inside each worker
        per_worker_losses = ray.get(
            [worker.train_one_epoch.remote() for worker in workers]
        )
        avg_loss = sum(per_worker_losses) / len(per_worker_losses)
        epoch_losses.append(avg_loss)

    elapsed = time.perf_counter() - t_start

    # Retrieve final weights from process_idx-0 worker to evaluate test accuracy
    final_state_dict = ray.get(workers[0].get_model_state.remote())
    accuracy = evaluate_accuracy(final_state_dict, test_loader)

    return {
        "losses": epoch_losses,
        "acc": accuracy,
        "time": elapsed,
        "state_dict": final_state_dict,
    }


# Method 3 - Ring All-Reduce with async workers

# Ref: The blog link which I already mentioned
#
# Ring topology (N=4):
#   Worker 0 - Worker 1 - Worker 2 - Worker 3 - Worker 0  (clockwise)
#
#   Phase 1 - Share-Reduce (N-1 steps)
#     Each worker splits its flat gradient into N equal chunks.
#     In each step n, worker process_idx:
#       - sends chunk (process_idx - s) mod N to its right neighbor
#       - receives a chunk from its left neighbor
#       - accumulates the received chunk into chunk (process_idx - s - 1) mod N
#     After N-1 steps, each worker owns the fully-summed chunk at index (process_idx+1) % N.
#     This phase reduces communication by only passing partial sums around the ring.
#
#   Phase 2 - Share-Only (N-1 steps)
#     In each step n, worker process_idx:
#       - sends chunk (process_idx - n + 1) mod N to its right neighbor
#       - receives a chunk from its left neighbor
#       - overwrites chunk (process_idx - n) mod N with the received chunk
#     After N-1 steps, every worker holds all fully-summed chunks.
#     This phase simply propagates the already-reduced chunks around the ring.
#
#   Divide by N to get the average gradient.
#
# Why async workers?
# In a normal (sync) worker, if train_one_epoch() is waiting for inbox.get(), the worker can't run other methods.
#   the worker cannot process new method calls, so receive_chunk() from the left
#   neighbor would queue up and never run, causing a deadlock.
#   With an async worker, the asyncio event loop can run receive_chunk() while
#   train_one_epoch() is suspended on "await inbox.get()", avoiding the deadlock.


@ray.remote  # @ray.remote turns this class into a worker: each instance runs in its own isolated process, allowing true parallel execution across CPU cores without Python's GIL getting in the way
class RingWorker:
    # Async worker that participates in ring all-reduce training.

    def __init__(
        self, process_idx, num_workers, init_state_dict, worker_images, worker_labels
    ):
        self.process_idx = process_idx
        self.num_workers = num_workers
        self.gradient_queue = asyncio.Queue()  # receives gradient chunks from left neighbor

        # Local model replica - initialized to the same weights as every other worker
        self.model = LeNet5()
        self.model.load_state_dict({k: v.clone() for k, v in init_state_dict.items()})
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        self.criterion = nn.CrossEntropyLoss()

        self.worker_images = worker_images  # this worker's slice of the dataset
        self.worker_labels = worker_labels
        self.right_worker = None  # wired up via set_right_neighbor()

    def set_right_neighbor(self, right_worker_handle):
        # Connect this worker to its right neighbor in the ring.
        self.right_worker = right_worker_handle

    async def receive_chunk(self, chunk):
        # Called by the left neighbor to deliver a gradient chunk (fire-and-forget).
        # Because this is async, the event loop runs it while train_one_epoch() waits.
        await self.gradient_queue.put(chunk)

    async def train_one_epoch(self):
        # One full training epoch using ring all-reduce for gradient synchronization.
        # Returns the scalar local loss; the driver averages these across workers for logging.

        # 1. Forward pass and backward pass on this worker's data shard
        self.optimizer.zero_grad()
        output = self.model(self.worker_images)
        loss = self.criterion(output, self.worker_labels)
        loss.backward()
        local_loss = loss.item()

        # 2. Flatten gradient and split into N equal-sized chunks, one per worker.
        # Why flatten? The model has parameters of many different shapes. Concatenating them
        # into one flat vector lets us split by index into equal chunks without worrying about
        # layer boundaries, and makes the ring protocol index arithmetic straightforward.
        # Why clone? p.grad is an internal PyTorch buffer. Cloning it before concatenation
        # ensures our flat_grad is an independent tensor that won't be affected if the model
        # later clears or overwrites its gradients.
        flat_grad = torch.cat(
            [p.grad.reshape(-1).clone() for p in self.model.parameters()]
        )
        total_elems = flat_grad.numel()  # total scalar elements across all parameters
        chunk_size = (total_elems + self.num_workers - 1) // self.num_workers
        padded_len = chunk_size * self.num_workers  # pad to exact multiple

        padded = torch.zeros(padded_len)
        padded[:total_elems] = flat_grad
        chunks = [
            padded[i * chunk_size : (i + 1) * chunk_size].clone()
            for i in range(self.num_workers)
        ]  # chunks[i] owned by worker i

        # 3. Phase 1 - Share-Reduce (N-1 steps)
        # Each worker sends a chunk clockwise and accumulates what it receives from the left.
        # After N-1 steps, each worker holds the fully-summed version of exactly one chunk.
        for step in range(self.num_workers - 1):
            send_idx = (self.process_idx - step + self.num_workers) % self.num_workers
            recv_idx = (self.process_idx - step - 1 + self.num_workers) % self.num_workers

            # Non-blocking send to right neighbor (event loop stays free)
            self.right_worker.receive_chunk.remote(chunks[send_idx].clone())
            # Suspend here; event loop runs receive_chunk() from left neighbor
            incoming_chunk = await self.gradient_queue.get()
            chunks[recv_idx] = chunks[recv_idx] + incoming_chunk  # accumulate partial sum

        # 4. Phase 2 - Share-Only (N-1 steps)
        # Each worker now passes its fully-summed chunk around the ring without accumulating.
        # After N-1 steps, every worker holds all fully-summed chunks.
        for step in range(self.num_workers - 1):
            send_idx = (self.process_idx - step + 1 + self.num_workers) % self.num_workers
            recv_idx = (self.process_idx - step + self.num_workers) % self.num_workers

            self.right_worker.receive_chunk.remote(chunks[send_idx].clone())
            incoming_chunk = await self.gradient_queue.get()
            chunks[recv_idx] = incoming_chunk  # overwrite with the fully-summed chunk

        # 5. Reassemble, divide by N to get the average, and take optimizer step.
        # We concatenate all chunks back into one flat vector and trim the padding we added earlier.
        # Dividing by num_workers converts the summed gradients into an average.
        avg_grad = torch.cat(chunks)[:total_elems] / self.num_workers

        # Scatter the averaged flat gradient back into each parameter's .grad field.
        # numel() tells us how many elements belong to each parameter so we can correctly
        # slice avg_grad. clone() makes each param.grad independent of avg_grad so the
        # optimizer doesn't accidentally read stale data if avg_grad is modified later.
        offset = 0
        for param in self.model.parameters():
            n = param.numel()  # number of scalar elements in this parameter tensor
            param.grad = avg_grad[offset : offset + n].view(param.shape).clone()
            offset += n
        self.optimizer.step()

        return local_loss

    def get_model_state(self):
        # Return model weights; called by driver after training to measure accuracy.
        return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}


def train_ring_all_reduce(worker_shards, init_state_dict, num_epochs, test_loader):
    # Driver for ring all-reduce.
    # Creates num_workers async workers, wires them into a ring,
    # then runs num_epochs rounds of fully-parallel training.
    # Create one async worker per worker process_idx
    workers = [
        RingWorker.remote(
            process_idx,
            num_workers,
            init_state_dict,
            worker_shards[process_idx][0],  # images for this worker's shard
            worker_shards[process_idx][1],  # labels for this worker's shard
        )
        for process_idx in range(num_workers)
    ]

    # Wire workers into a ring: worker[process_idx].right_worker = worker[(process_idx+1) % N]
    for process_idx in range(num_workers):
        right_process_idx = (process_idx + 1) % num_workers
        ray.get(workers[process_idx].set_right_neighbor.remote(workers[right_process_idx]))

    epoch_losses = []
    t_start = time.perf_counter()

    for _ in range(num_epochs):
        # All workers train concurrently; ring communication happens inside each worker
        per_worker_losses = ray.get(
            [worker.train_one_epoch.remote() for worker in workers]
        )
        avg_loss = sum(per_worker_losses) / len(per_worker_losses)
        epoch_losses.append(avg_loss)

    elapsed = time.perf_counter() - t_start

    # Retrieve final weights from process_idx-0 worker to evaluate test accuracy
    final_state_dict = ray.get(workers[0].get_model_state.remote())
    accuracy = evaluate_accuracy(final_state_dict, test_loader)

    return {
        "losses": epoch_losses,
        "acc": accuracy,
        "time": elapsed,
        "state_dict": final_state_dict,
    }



#### PLOTTING ####
def plot_results(results):
    ### Resusing from previous assignments
    colors = {
        "Naive (single)": "forestgreen",
        "All-Reduce": "steelblue",
        "Ring All-Reduce": "coral",
    }

    method_names = list(results.keys())
    accuracies = [results[m]["acc"] for m in method_names]
    train_times = [results[m]["time"] for m in method_names]

    # Plot 1: training loss curves
    fig1 = plt.figure(figsize=(7, 5))
    ax1 = fig1.add_axes([0.12, 0.12, 0.82, 0.76])
    for method_name, result in results.items():
        ax1.plot(result["losses"], label=method_name, color=colors[method_name], linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Average Loss")
    ax1.set_title("Training Loss - Data Parallel")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.savefig("data_parallel_training_loss.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to data_parallel_training_loss.png")

    # Plot 2: training time bars
    fig2 = plt.figure(figsize=(7, 5))
    ax2 = fig2.add_axes([0.12, 0.12, 0.82, 0.76])
    time_bars = ax2.bar(
        method_names,
        train_times,
        color=[colors[m] for m in method_names],
        width=0.4,
        zorder=2,
    )
    ax2.set_ylabel("Training Time (s)")
    ax2.set_title("Training Time - Data Parallel")
    ax2.grid(axis="y", alpha=0.3, zorder=1)
    for bar, t in zip(time_bars, train_times):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02 * max(train_times),
            f"{t:.1f}s",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig2.savefig("data_parallel_training_time.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to data_parallel_training_time.png")

    # Plot 3: accuracy bars
    fig3 = plt.figure(figsize=(7, 5))
    ax3 = fig3.add_axes([0.12, 0.12, 0.82, 0.76])
    acc_bars = ax3.bar(
        method_names,
        accuracies,
        color=[colors[m] for m in method_names],
        width=0.4,
        zorder=2,
    )
    ax3.set_ylim(0, 110)
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_title("Test Accuracy - Data Parallel")
    ax3.grid(axis="y", alpha=0.3, zorder=1)
    for bar, acc in zip(acc_bars, accuracies):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    fig3.savefig("data_parallel_accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved to data_parallel_accuracy.png")




def load_mnist_dataset():
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    full_train = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    full_test = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    test_loader = DataLoader(full_test, batch_size=1000, shuffle=False)
    return full_train,test_loader



#### MAIN RUN FUNCTION - loads data, runs both training methods, and plots results ####
def run(num_samples, num_epochs):
    ray.init(ignore_reinit_error=True)  # start Ray to create processes (no-op if already running)

    ## Load MNIST Dataset
    full_train, test_loader = load_mnist_dataset()

    ## For a fair comparison, we sample the same subset of training data for all methods. We set a fixed random seed to ensure reproducibility, and we shard the sampled data evenly across the workers for the distributed methods.
    torch.manual_seed(42)
    
    
    ## We randomly sample num_samples examples from the full training set to create a smaller dataset for faster experimentation. This subset is used for all three methods to ensure a fair comparison. The sampled images and labels are stored in tensors for efficient processing.
    sample_indices = torch.randperm(len(full_train))[:num_samples] #Randomly permute the indices of the full training dataset and take the first num_samples indices to create a random sample of the training data.
    all_images = torch.stack([full_train[i][0] for i in sample_indices]) #We iterate over the sampled indices and extract the corresponding images from the full training dataset. The images are stacked into a single tensor (all_images) for efficient processing during training.
    all_labels = torch.tensor([full_train[i][1] for i in sample_indices]) #Similarly, we extract the corresponding labels for the sampled indices and store them in a tensor (all_labels).

    
    # Split the sampled data evenly among workers
    shard_size = num_samples // num_workers #Assumed that the input is divisible by num_workers for simplicity. Each worker will receive an equal portion of the data.
    worker_shards = [
        (
            all_images[worker_idx * shard_size : (worker_idx + 1) * shard_size],
            all_labels[worker_idx * shard_size : (worker_idx + 1) * shard_size],
        )
        for worker_idx in range(num_workers)
    ]
    print("Shard sizes per worker:", [len(labels) for _, labels in worker_shards])

    # Both methods start from identical initial weights
    torch.manual_seed(0) #Set a fixed random seed to ensure that the initial weights of the model are the same across all three training methods. This is important for a fair comparison, as it ensures that any differences in convergence or final accuracy are due to the training method itself rather than differences in initialization.
    #We create an instance of the LeNet5 model and extract its initial state dictionary, which contains the model's weights and biases. We clone the values to ensure that each method starts with the same initial parameters, allowing for a fair comparison of their training performance.
    init_state_dict = {k: v.clone() for k, v in LeNet5().state_dict().items()}
    ## .clone in pytorch is equivalent to copy.deepcopy for tensors. It creates a new tensor with the same data but a different memory location, ensuring that modifications to one tensor do not affect the other. This is important here to ensure that each training method starts with the same initial weights without sharing references that could lead to unintended side effects during training.

    print(f"Running data-parallel MNIST with {num_workers} workers, {num_epochs} epochs, {num_samples} samples.")

    results = dict()

    ### Naive method
    print("\nStarting naive single-process training...")
    naive_res = train_naive(
        all_images, all_labels, init_state_dict, num_epochs, test_loader
    )
    results["Naive (single)"] = naive_res
    print(f"  Done. time={naive_res['time']:.2f}s   acc={naive_res['acc']:.2f}%")

    ### Method 2: All-Reduce via async workers (every worker to every other)
    ## Calling it mesh because every worker needs to communicate with every other worker
    print("\nStarting All-Reduce training across workers...")
    allreduce_res = train_all_reduce_mesh(
        worker_shards, init_state_dict, num_epochs, test_loader
    )
    results["All-Reduce"] = allreduce_res
    print(f"  Done. time={allreduce_res['time']:.2f}s   acc={allreduce_res['acc']:.2f}%")

    ### Method 3: Ring All-Reduce via async workers
    print("\nStarting Ring All-Reduce training across workers...")
    ring_res = train_ring_all_reduce(
        worker_shards, init_state_dict, num_epochs, test_loader
    )
    results["Ring All-Reduce"] = ring_res
    print(f"  Done. time={ring_res['time']:.2f}s   acc={ring_res['acc']:.2f}%")

    # Summary
    print("\nResults summary:")
    print(f"  {'Method':<28} {'Accuracy (%)':>12} {'Time (s)':>10}")
    print(f"  {'-' * 50}")
    for name, res in results.items():
        print(f"  {name:<28} {res['acc']:>12.2f} {res['time']:>10.2f}")

    # Dump results to JSON so model_parallelism_ray.py can load them with --compare
    # state_dict tensors are not JSON-serializable, so we only save losses, acc, and time
    json_payload = {name: {"losses": res["losses"], "acc": res["acc"], "time": res["time"]} for name, res in results.items()}
    with open("data_parallel_results.json", "w") as f:
        json.dump(json_payload, f, indent=2)
    print("Results saved to data_parallel_results.json")

    ray.shutdown()  # shut down workers before plotting to avoid GUI/subprocess conflicts with matplotlib

    plot_results(results)
    return results


# Entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Data-parallel MNIST training (Naive vs All-Reduce vs Ring All-Reduce)"
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        type=int,
        default=100,
        help="Total training samples (default 100)",
    )
    parser.add_argument(
        "-e", "--epochs", type=int, default=100, help="Training epochs (default 100)"
    )
    args = parser.parse_args()
    print(f"Parsed arguments: {args}")
    run(args.num_samples, args.epochs)
