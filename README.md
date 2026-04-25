# Fashion-MNIST MLP From Scratch

This project implements a three-layer neural network classifier for Fashion-MNIST using NumPy only. It includes custom automatic differentiation, backpropagation, training, validation, testing, and hyperparameter search modules.

## Project Structure

- `src/autograd.py`: tensor operations, automatic differentiation, cross-entropy loss, and L2 regularization
- `src/data.py`: Fashion-MNIST downloading, parsing, preprocessing, and batch iteration
- `src/model.py`: linear layers and three-layer MLP definition
- `src/optim.py`: SGD optimizer and learning rate decay
- `src/trainer.py`: training loop, validation-based model selection, and checkpoint saving
- `src/search.py`: grid search and random search
- `train.py`: training entry point
- `test.py`: evaluation entry point
- `search_hparams.py`: hyperparameter search entry point

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py --epochs 20 --learning-rate 0.05 --hidden-dims 256 128 --activation relu
```

Run hyperparameter search:

```bash
python search_hparams.py --mode grid --epochs 20
```

Evaluate the best model:

```bash
python test.py --checkpoint checkpoints/best_model.npz --hidden-dims 256 128 --activation relu
```