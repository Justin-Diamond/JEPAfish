# Training JEPAfish

**Training is optional.** The [native engine](../engine/README.md) already contains the two release checkpoints. The [release manifest](release.json) records their SHA-256 digests, data split, validation results, per-concept measurements and epoch history.

The v0.1.0 training run used 1,000,000 annotated Lichess games for training and 2,000 separate games for validation. That yielded 54,759,348 eligible training positions and 106,199 validation positions. Training ran for ten epochs with seed 42 and a maximum batch size of 8,192. The lowest validation sigmoid mean squared error occurred at epoch ten.

## Data and training

Run commands from the repository root in a fresh Python 3.12 environment. The [requirements file](requirements.txt) lists the package versions used for the release checks. PyTorch uses CUDA when available and otherwise runs on CPU. The full experiment needs substantial storage and memory. The trainer keeps the raw positions in host memory and transfers one shuffled block at a time to the training device.

1. Install dependencies. The Python data preparation path requires no C++ compiler.

   ```sh
   python -m pip install -r training/requirements.txt
   ```

2. Stream the first 50,000 eligible annotated games from the April 2016 [Lichess database](https://database.lichess.org/). Convert them to 100 shards of 500 games each. The download keeps annotated move lines and omits player headers.

   ```sh
   python training/download.py
   python training/prepare.py
   ```

3. Check the training loop on a small subset before preparing the rest. This test compares a two-epoch run with a run resumed after one epoch. The calibration command checks the published window thresholds on one position from each of 4,000 training games.

   ```sh
   python training/dozen_million.py --smoke
   python engine/super384.py --calibrate
   ```

4. Extend the corpus through December 2017 and train the release architecture.

   ```sh
   python training/expand.py
   python training/expand.py --extra
   python training/million_data.py
   python training/dozen_million.py
   ```

   To accelerate the last data preparation step, run `python training/prepare_fast.py --build` with Zig 0.14.1, then use `python training/million_data.py --fast` in place of the third command.

The split reserves shards 000–003 for validation and uses shards 004–2003 for training. The loader starts at ply six and requires at least four further plies in the same game. Shuffling preserves game boundaries. The trainer checks the original corpus size and initialization. To resume an incomplete run, use `python training/dozen_million.py --resume` with the same files and device.

## Where the learning happens

- [dozen_width.py](dozen_width.py) builds the 192-unit views, fixed selectors and predictor. [scale.py](scale.py) defines the accumulator and the 64-unit hidden layer.
- [prepare.py](prepare.py) supplies material, space, activity and king safety. [dozen.py](dozen.py), [extra_labels.py](extra_labels.py) and [nq_targets.py](nq_targets.py) define the remaining targets and evaluation metrics.
- [train.py](train.py) contains the joint loss in `fit`. The JEPA task masks about 12% of current activations and predicts all 384 features from the board four plies later. The target encoder follows an exponential moving average of the online encoder. A variance penalty discourages constant features.
- [dozen_million.py](dozen_million.py) prepares 20 shuffled blocks, caches labels, checkpoints after every epoch and exports the best model. The standalone trainer checks the original initialization directly, so it needs no pilot model.

The output files are `models/dozen-million/dozen.nnue` and `models/dozen-million/dozen.predictor`. To try new weights, copy the native source directory, replace `live.nnue` and `live.nnue.pred` in that copy and use the manual compiler command. The release verifier checks the published digests and will reject changed weights. Hardware and numerical differences can affect retraining results.
