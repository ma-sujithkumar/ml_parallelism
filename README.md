# ML Parallelism

This project explores data parallelism for training a LeNet-5 model on MNIST. It compares three approaches side by side so you can see how gradient synchronization affects training speed and accuracy.

## What it does

Three training methods are implemented:

**Naive (single process)** - straightforward single-process training, no distribution. Used as the baseline.

**All-Reduce (mesh)** - 4 workers train on their own data shard in parallel. After each backward pass, every worker sends its gradient to all other workers and averages them before updating. Full mesh communication, every worker talks to every other worker each epoch.

**Ring All-Reduce** - same idea but communication follows a ring topology. Workers pass gradient chunks around the ring in two phases (share-reduce, then share-only). This is more bandwidth-efficient than mesh since no worker sends the full gradient to everyone.

Ray is used only to spawn and manage the worker processes. Async workers are needed to avoid deadlocks while workers wait on gradient messages from their neighbors.

## Files

- `lenet_model.py` - LeNet-5 architecture (reused from prior assignments)
- `data_parallelism.py` - all three training methods + plotting
- `data_parallel_results.json` - saved results from a sample run
- `data_parallel_training_loss.png` - training loss curves across methods
- `data_parallel_training_time.png` - training time comparison
- `assignment_3_report.pdf` - full writeup

## How to run

Install dependencies:

```
pip install torch torchvision ray matplotlib numpy
```

Run with defaults (100 samples, 100 epochs):

```
python data_parallelism.py
```

Or specify your own values:

```
python data_parallelism.py --num-samples 400 --epochs 50
```

MNIST data downloads automatically to `data/` on first run.
