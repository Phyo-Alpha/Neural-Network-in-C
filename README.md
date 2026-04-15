# Neural Network in C from Scratch

A fully hand-written feedforward neural network in pure C — no libraries, no frameworks. Every matrix operation, activation function, loss computation, and gradient is implemented from first principles.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Module Architecture](#module-architecture)
3. [How a Neural Network Works](#how-a-neural-network-works)
4. [The Forward Pass](#the-forward-pass)
5. [Loss Functions](#loss-functions)
6. [Backpropagation](#backpropagation)
7. [The Training Loop](#the-training-loop)
8. [Data Pipeline](#data-pipeline)
9. [Build & Run](#build--run)
10. [Examples](#examples)
11. [Key Design Decisions](#key-design-decisions)

---

## Project Structure

```
neural-network/
├── includes/          # Header files (public API)
│   ├── matrix.h       # Matrix struct and all linear algebra
│   ├── activation.h   # Activation functions and derivatives
│   ├── loss.h         # Loss functions and gradients
│   ├── layer.h        # Single layer (forward + backward)
│   ├── network.h      # Full network (train, predict, save/load)
│   └── utils.h        # CSV loader, normalization, accuracy
├── src/               # Implementations
│   ├── matrix.c
│   ├── activation.c
│   ├── loss.c
│   ├── layer.c
│   ├── network.c
│   └── utils.c
├── examples/
│   ├── xor.c          # XOR gate — sanity check
│   └── iris.c         # Iris flower classification
├── tests/
│   ├── test_matrix.c      # Matrix algebra tests
│   ├── test_activation.c  # Activation + numerical derivative tests
│   └── test_backprop.c    # Gradient check + XOR convergence
├── data/
│   └── iris.csv
└── Makefile
```

---

## Module Architecture

Each module depends only on what it needs. The dependency graph flows strictly upward — no circular dependencies.

```mermaid
graph TD
    matrix["matrix.h/c\n─────────────\nMatrix struct\nMultiply, Add, Transpose\nHadamard, Softmax\nBias broadcast"]

    activation["activation.h/c\n─────────────\nSigmoid / ReLU / Tanh\nSoftmax / Linear\nDerivatives for each"]

    loss["loss.h/c\n─────────────\nMSE loss + gradient\nCross-entropy + gradient\nFused Softmax+CE gradient"]

    utils["utils.h/c\n─────────────\nCSV loader\nMin-max normalization\nShuffle + Train/Test split\nAccuracy (argmax)"]

    layer["layer.h/c\n─────────────\nLayer struct\nlayer_create / layer_free\nlayer_forward\nlayer_backward"]

    network["network.h/c\n─────────────\nNetwork struct\nxavier_init / he_init\nnetwork_forward\nnetwork_backward\nnetwork_train\nnetwork_save / load"]

    examples["examples/\n─────────────\nxor.c\niris.c"]
    tests["tests/\n─────────────\ntest_matrix\ntest_activation\ntest_backprop"]

    matrix --> activation
    matrix --> loss
    matrix --> utils
    activation --> layer
    matrix --> layer
    layer --> network
    loss --> network
    network --> examples
    network --> tests
    utils --> examples
```

---

## How a Neural Network Works

A neural network is a chain of **layers**. Each layer learns a linear transformation followed by a non-linear squash (the activation function). By stacking layers, the network can learn arbitrarily complex input-output mappings.

```mermaid
graph LR
    input(["Input X\n(features)"])

    subgraph hidden ["Hidden Layer — learns features"]
        h1(["Neuron 1"])
        h2(["Neuron 2"])
        h3(["Neuron 3"])
        h4(["Neuron 4"])
    end

    subgraph output ["Output Layer — makes prediction"]
        o1(["Neuron 1\n(class 1)"])
        o2(["Neuron 2\n(class 2)"])
        o3(["Neuron 3\n(class 3)"])
    end

    loss_node(["Loss\n∂L/∂ŷ"])

    input --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> o1 & o2 & o3
    o1 & o2 & o3 --> loss_node

    style hidden fill:#dbeafe,stroke:#3b82f6
    style output fill:#dcfce7,stroke:#22c55e
```

Each arrow carries a **weight**. Learning means adjusting all weights so that the network's output matches the desired target — that's what training does.

---

## The Forward Pass

The forward pass propagates input data through every layer to produce a prediction. Each layer applies one matrix multiply, one bias add, and one activation function.

```mermaid
flowchart LR
    X(["X\nbatch × features"])

    subgraph L1 ["Layer 1"]
        direction TB
        W1["W₁\nfeatures × hidden"]
        b1["b₁\n1 × hidden"]
        Z1["Z₁ = X·W₁ + b₁\nbatch × hidden"]
        A1["A₁ = f(Z₁)\nbatch × hidden"]
        W1 --> Z1
        b1 --> Z1
        Z1 --> A1
    end

    subgraph L2 ["Layer 2"]
        direction TB
        W2["W₂\nhidden × output"]
        b2["b₂\n1 × output"]
        Z2["Z₂ = A₁·W₂ + b₂\nbatch × output"]
        A2["A₂ = softmax(Z₂)\nbatch × output"]
        W2 --> Z2
        b2 --> Z2
        Z2 --> A2
    end

    Loss(["Loss\nL(A₂, Y)"])

    X --> L1 --> L2 --> Loss

    style L1 fill:#dbeafe,stroke:#3b82f6
    style L2 fill:#dcfce7,stroke:#22c55e
```

**What gets cached at each layer (needed for backprop):**

| Cached value | Variable | Why |
|---|---|---|
| Layer input | `inputs` | Needed to compute `dW = inputsᵀ × dZ` |
| Pre-activation | `z` | Needed to compute `f'(z)` for `dZ` |
| Post-activation | `a` | Passed as input to the next layer |

**Activation functions available:**

| Function | Formula | Use for |
|---|---|---|
| Sigmoid | `1 / (1 + e⁻ˣ)` | Binary output |
| ReLU | `max(0, x)` | Hidden layers (fast, modern default) |
| Tanh | `(eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)` | Hidden layers (zero-centered, great for XOR) |
| Softmax | `eˣⁱ / Σ eˣʲ` (row-wise) | Multi-class output |
| Linear | `x` | Regression output |

---

## Loss Functions

The loss measures how wrong the network's prediction is. It produces a single scalar — lower is better.

```mermaid
graph TD
    pred(["Predicted ŷ"])
    true(["True label Y"])

    mse["MSE\nL = (1/n)·Σ(ŷ - y)²\n\ndL/dŷ = (2/n)·(ŷ - y)\n\nUse for: regression"]

    bce["Cross-Entropy\nL = -(1/m)·Σ y·log(ŷ)\n\nFused gradient with Softmax:\ndL/dZ = (ŷ - y)/m\n\nUse for: classification"]

    pred & true --> mse
    pred & true --> bce

    style mse fill:#fef9c3,stroke:#ca8a04
    style bce fill:#fce7f3,stroke:#db2777
```

The **fused Softmax + Cross-Entropy gradient** `(ŷ - y) / m` is a key identity: because the two operations cancel each other's complexity, the combined gradient is simply the difference between prediction and target. This is numerically stable and avoids computing the full Jacobian of Softmax.

---

## Backpropagation

Backprop applies the **chain rule** in reverse — starting from the loss, it computes how much each weight contributed to the error, then nudges every weight in the direction that reduces the loss.

```mermaid
flowchart RL
    Loss(["∂L"])

    subgraph OutBack ["Output Layer — backward"]
        direction TB
        dZ2["dZ₂ = ŷ - y / m\n(fused Softmax+CE gradient)"]
        dW2["dW₂ = A₁ᵀ · dZ₂"]
        db2["db₂ = Σcols(dZ₂)"]
        dA1["dA₁ = dZ₂ · W₂ᵀ\n← passed to prev layer"]
        dZ2 --> dW2 & db2 & dA1
    end

    subgraph HidBack ["Hidden Layer — backward"]
        direction TB
        dZ1["dZ₁ = dA₁ ⊙ f'(Z₁)\n(Hadamard with activation deriv)"]
        dW1["dW₁ = Xᵀ · dZ₁"]
        db1["db₁ = Σcols(dZ₁)"]
        dZ1 --> dW1 & db1
    end

    Update["Weight update\nW  ←  W - lr · dW\nb  ←  b - lr · db"]

    Loss --> dZ2
    dA1 --> dZ1
    dW2 & db2 & dW1 & db1 --> Update

    style OutBack fill:#dcfce7,stroke:#22c55e
    style HidBack fill:#dbeafe,stroke:#3b82f6
    style Update fill:#fce7f3,stroke:#db2777
```

**The chain rule in one diagram:**

```mermaid
graph LR
    dL["∂L/∂A_out\n(loss gradient)"]
    dZ["∂L/∂Z\n= dA ⊙ f'(Z)\n(activation gate)"]
    dW["∂L/∂W\n= Xᵀ · dZ / m\n(weight gradient)"]
    dA_prev["∂L/∂A_prev\n= dZ · Wᵀ\n(error signal\nto previous layer)"]

    dL -->|"element-wise\nmultiply f'(Z)"| dZ
    dZ -->|"matrix multiply\nwith cached input"| dW
    dZ -->|"matrix multiply\nwith weights"| dA_prev

    style dL fill:#fef3c7
    style dZ fill:#dbeafe
    style dW fill:#dcfce7
    style dA_prev fill:#fce7f3
```

**Why is `f'(Z)` applied at `Z` and not `A`?**
The chain rule gives `∂L/∂Z = ∂L/∂A · ∂A/∂Z`. Since `A = f(Z)`, we have `∂A/∂Z = f'(Z)` — the derivative evaluated at the pre-activation values. This is why `Z` is cached during the forward pass.

---

## The Training Loop

```mermaid
flowchart TD
    Start(["Start\nEpoch loop"])
    Shuffle["Shuffle dataset\n(Fisher-Yates)"]
    Batch["Extract mini-batch\nbatch_X, batch_Y"]
    Forward["Forward pass\npred = network_forward(batch_X)"]
    Loss["Compute loss\nL = loss_fn(pred, batch_Y)"]
    Backward["Backward pass\nnetwork_backward(pred, batch_Y)\n→ updates all W and b in place"]
    More{"More\nbatches?"}
    Log{"Log epoch?\n(if verbose)"}
    Print["Print epoch loss"]
    NextEpoch{"More\nepochs?"}
    Done(["Done"])

    Start --> Shuffle --> Batch --> Forward --> Loss --> Backward --> More
    More -- Yes --> Batch
    More -- No --> Log
    Log -- Yes --> Print --> NextEpoch
    Log -- No --> NextEpoch
    NextEpoch -- Yes --> Shuffle
    NextEpoch -- No --> Done

    style Forward fill:#dbeafe,stroke:#3b82f6
    style Backward fill:#dcfce7,stroke:#22c55e
    style Loss fill:#fef9c3,stroke:#ca8a04
```

**Mini-batch gradient descent** processes the data in small chunks (default 16 samples). This is a middle ground between:
- **Full-batch GD** — exact gradient but slow per epoch, memory-heavy
- **Stochastic GD (batch=1)** — fast updates but very noisy

---

## Data Pipeline

How raw CSV data flows into training for the Iris example:

```mermaid
flowchart TD
    CSV["iris.csv\n150 rows × 5 columns\n(4 features + 1 class label)"]

    Load["dataset_load_csv()\n• Count rows\n• Parse features as doubles\n• One-hot encode class label"]

    Raw["Dataset\nX: (150 × 4)  features\nY: (150 × 3)  one-hot labels"]

    Norm["normalize_minmax()\nScale each feature column\nto [0, 1] independently"]

    Shuffle["dataset_shuffle()\nFisher-Yates on rows\n(keeps X and Y aligned)"]

    Split["dataset_split(0.8)\nTrain: 120 samples\nTest:   30 samples"]

    TrainLoop["network_train()\n2000 epochs\nbatch_size = 16"]

    Eval["network_predict()\nCompute accuracy()\n(argmax comparison)"]

    CSV --> Load --> Raw --> Norm --> Shuffle --> Split --> TrainLoop --> Eval

    style CSV fill:#fef9c3,stroke:#ca8a04
    style Norm fill:#dbeafe,stroke:#3b82f6
    style TrainLoop fill:#dcfce7,stroke:#22c55e
    style Eval fill:#fce7f3,stroke:#db2777
```

**One-hot encoding** converts integer class labels into vectors the network can predict probabilities against:

```
class=0  →  [1, 0, 0]
class=1  →  [0, 1, 0]
class=2  →  [0, 0, 1]
```

The Softmax output layer then produces a probability distribution over these three classes, and Cross-Entropy penalizes how far the predicted distribution is from the one-hot truth.

---

## Build & Run

### Prerequisites

- GCC (or any C99-compatible compiler)
- `make`

### Build everything

```bash
make all
```

This produces: `xor`, `iris`, `test_matrix`, `test_activation`, `test_backprop`.

### Run tests

```bash
make test
```

Expected output: **46 / 46 tests pass** across three suites:

| Suite | Tests | What it verifies |
|---|---|---|
| `test_matrix` | 20 | `A×I=A`, `(AB)ᵀ=BᵀAᵀ`, bias broadcast, softmax row-sums |
| `test_activation` | 21 | Values + numerical derivative check: `f'(x) ≈ (f(x+h)-f(x-h))/2h` |
| `test_backprop` | 5 | Loss=0 at target, gradient check (rel error < 1e-3), XOR convergence |

### Run examples

```bash
make run_xor    # XOR gate, should reach 100% accuracy
make run_iris   # Iris classification, should reach ~97-100% test accuracy
```

---

## Examples

### XOR Gate

XOR is the canonical test for non-linear learning — it cannot be solved by a single linear boundary.

```
Input    Target    Learned
[0, 0]    0       → ~0.00   ✓
[0, 1]    1       → ~0.99   ✓
[1, 0]    1       → ~0.99   ✓
[1, 1]    0       → ~0.01   ✓
```

**Architecture:** `2 → 4 (Tanh) → 1 (Sigmoid)` · **Loss:** MSE · **lr:** 0.5

The hidden Tanh layer creates curved decision boundaries that together carve out the XOR region.

### Iris Classification

The classic multi-class benchmark: classify flowers by sepal/petal measurements.

**Architecture:** `4 → 16 (ReLU) → 3 (Softmax)` · **Loss:** Cross-Entropy · **lr:** 0.01  
**Result:** ~97–100% test accuracy on 30 held-out samples.

---

## Key Design Decisions

### Row-major batch convention

All matrices are stored in row-major order. Samples are **rows** — an input batch of 8 samples with 4 features is a `(8 × 4)` matrix. This means the forward pass is:

```
Z = X · W + b       where X is (batch × in), W is (in × out)
```

rather than the column-major `Z = W·X + b` convention you sometimes see. Both are equivalent; this one maps naturally to C arrays.

### Gradient normalization — one division only

The MSE derivative already divides by the total number of elements (`2/n`), which includes the batch size. The weight update therefore does **not** divide by batch size again:

```c
// layer_backward
W -= lr * (Xᵀ · dZ)    // dZ already carries the 1/m factor
```

Dividing by `m` twice (a common textbook error) would silently make the effective learning rate `lr/m` times too small — training would still converge, just very slowly.

### Fused Softmax + Cross-Entropy gradient

Instead of separately computing `∂CE/∂A` and then `∂A/∂Z` (the full Softmax Jacobian), we use the identity:

```
∂CE/∂Z = ŷ - y
```

This is both numerically stable (avoids large exponentials in the Jacobian) and computationally efficient (O(n) vs O(n²)).

### Memory ownership

Every function that returns a `Matrix` allocates new memory. The caller is responsible for calling `free_matrix()`. Layer caches (`z`, `a`, `inputs`) are owned by the layer and updated in-place on each forward pass — the old allocation is freed before the new value is stored.

### Xavier vs He initialization

| Init | Formula | When to use |
|---|---|---|
| Xavier | `U[-√(6/(in+out)), +√(6/(in+out))]` | Sigmoid / Tanh layers |
| He | `N(0, √(2/in))` | ReLU layers |

Both prevent activations from vanishing (too-small weights → all outputs ≈ 0) or exploding (too-large weights → saturated activations) at initialization.

---

## Gradient Check — How We Know Backprop is Correct

The numerical gradient check in `tests/test_backprop.c` independently verifies every weight gradient using finite differences:

```
grad_numeric  = (L(w + ε) - L(w - ε)) / (2ε)     ε = 1e-5
grad_analytic = extracted from backprop weight update
relative_err  = |numeric - analytic| / max(|both|, 1e-8)
PASS if rel_err < 1e-3
```

All weights in all layers pass this check — confirming the chain rule implementation is correct.
