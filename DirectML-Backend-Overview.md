This page provides a quick summary of the essential components of TensorFlow's architecture relevant to supporting a new device backend, like DirectML. This doc assumes a basic understanding of machine learning concepts such as models, inference, and training. A general overview of key TensorFlow concepts can be found [here](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/low_level_intro.md), and a more in-depth overview of TensorFlow internals can be found [here](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/extend/architecture.md).

## Important TensorFlow Concepts

At its heart, TensorFlow is all about building up a computational graph, or model, and executing it efficiently. The graph nodes represent operations, like *add*, and the graph edges represent data (tensors). The graph is executed within a *session*, and a session may include one or more *devices* that carry out the actual computation. Users build a graph with APIs at varying levels of abstraction: the lower-level APIs allow users to explicitly link together operations (e.g. [tf.raw_ops.Add](https://www.tensorflow.org/api_docs/python/tf/raw_ops/Add)), and higher-level APIs can represent subgraphs of operations (e.g. [tf.keras.layers.Dense](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense)). Regardless of which APIs are invoked, the computation boils down into ops running on TF devices like the CPU, GPU (CUDA), or DirectML (internally named "DML").

Below is a summary of important terms found throughout the TensorFlow project:

- [Operation](https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/Operation) : an abstract function that transforms data (e.g. add, convolve, multiply, reshape). In this doc, we may also refer to these as simply *ops* or *operators*.
- [Tensor](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/tensors.md) : a multi-dimensional array of data
- Device : abstraction for hardware that implements execution logic, such as a CPU or GPU
- Kernel : a device-specific implementation of an operation
- [Graph](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/graphs.md) : a computational model that comprises operations (nodes) and tensors (edges)
- [Session](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/low_level_intro.md#session) : the execution environment for a graph (contains runtime state)

TensorFlow has higher-level abstractions that build on the fundamental pieces above. These higher-level abstractions are not particularly important with respect to the backend, since internally the execution model still relies on graphs and sessions. However, it's worth noting these in case you encounter them in code:

 - [Estimator](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/estimators.md) : encapsulates a graph and session for high-level training/inference scenarios (e.g. linear regression)
 - [Layer](https://github.com/tensorflow/docs/blob/master/site/en/r1/guide/low_level_intro.md#layers) : a grouping of operators and tensors (e.g. dense)
- [Optimizer](https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/train/Optimizer) : an implementation of the [gradient descent](https://developers.google.com/machine-learning/glossary/#gradient-descent) algorithm, such as [Adam](https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/train/AdamOptimizer), which is used for training

## DirectML Backend

For the purposes of DirectML acceleration, supporting a new device type in TensorFlow 1.x involves code that, for the most part, falls into these buckets:

- **Device Runtime**: all the "glue" code necessary for TensorFlow's core runtime to interface with a device-specific backend. A device runtime is responsible for enumerating physical hardware (e.g. GPUs, or *adapters* in DirectX terminology), allocating resources, transferring memory between devices (e.g. between CPU and DirectML), managing various kinds of state, and delegating the computation of certain operations to device-specific *kernels*. For DirectML, most of this code is found under [tensorflow/core/common_runtime/dml](https://github.com/microsoft/tensorflow-directml/tree/directml/tensorflow/core/common_runtime/dml).

- **Device Kernels**: ops like *add* and *conv2d* are abstract functions with no concrete implementation. The implementation of an op is called a kernel, and every TF device statically registers kernels for the ops that it supports. A device can register many kernels for a single op so long as the signature of the kernel (input data types, output data types, and other constraints) is unique. Many DirectML kernels are found in files prefixed with `dml_` under the [tensorflow/core/kernels](https://github.com/microsoft/tensorflow-directml/tree/directml/tensorflow/core/kernels) directory; however, in some cases we modify existing source files when appropriate (e.g. the implementation is purely a registration that invokes CPU code).

- **External Code**: DirectML itself, along with some support headers to compile for WSL, are introduced in the repo under the [third_party/dml](https://github.com/microsoft/tensorflow-directml/tree/directml/third_party/dml) directory.

When TensorFlow executes a model, it partitions the underlying graph and assigns each partition to a device. The CPU might run part of the model, and DirectML might run another part. Most of this logic is handled automatically by the core TensorFlow runtime and is outside the scope of a device backend; however, there are ways to influence this partitioning both implicitly and explicitly. For example, the [*grappler* system](https://www.tensorflow.org/guide/graph_optimization?hl=ur) can have device-specific logic to simplify parts of the graph before it's executed. Additionally, there are heuristics that determine the device placement of ops based on which kernels a device registers: if a graph has ops A, B, and C and a device only implements op B then TF *may* execute all three ops on the CPU regardless. In short, the more ops a device implements the better the locality (and performance) is likely to be.