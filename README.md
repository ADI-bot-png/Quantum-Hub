# Quantum-Hub
This is my total study under the Quantum field 

All the topics handled are in time-sequence manner as its a proof of what i have worked on:--

## Realizing the Bloch Sphere
All of us studying this repository , know that The Bloch Sphere forms the basic of the Quantum field , the Hilbert space it holds and on a loose terms every aspect related to quantum is expressed through this Bloch sphere


So on a loose term we can say that , This section is about realizing the Introduction/ basics to QML and which will further integrate into fields of ERC and PQC in the coming future

It all starts with representing qubits' states analytically as partial mathematical distinct objects with its own characteristic property , borrowed from quantum mechanics , the notation used is the Dirac Notation , This notation gives a easy to understand method of viewing the quantum state as a matrix of complex number , and together they form the vector in a Hilbert space / Hilbert field 

                        The ket representation->    |1> = [0 1]  |0> = [1 0]
                        The Bra representation ->  <1| = [0      <0| = [1
                                                          1]            0]

Further curiosity to this field , function and its mechanism can be easily entertained through structural access to the internet

On my understanding , and according to the better scope of this documentation , let us focus on the visualization and realising the Hilbert space along with the Bloch sphere with the help of qubit manipulation (using quantum gates).



Long concept in crisp , ket are the quantum state representation of the qubit in matrix form and are subject to matrix transformations , such that the transformed matrices/output formed serves any purpose as the state declares. This can be explored further like linking the qubit to certain state and then linking it to any data , and actually having a structured probabilistic way to end up in a state , through multiple circuits (series of qubit manipulation either using gates or programmed logic) 



These matrix transformations are brought upon as Analogical to the gates used in (Classical) Bit manipulation , and hence have there name as "Quantum gates" 

The [Quantum Gates](https://github.com/ADI-bot-png/Quantum-Hubb/blob/main/Important%20concept%20documents/Quantum%20Gates.md) form the base of Quantum ML
But the Quantum gates Are , after all the simple operations on the multi-state possible Qubit , which will hardly be the case when dealing with Important algorithms , It will on its own be a a series of many Quantum gates applied in some predefined right order , ,, But how is such Circuit is formed 


This Circuit is Formed by series of transformations which will transform them through and into simple gates , this breakdown of any process into simpler gates and so as to make Quantum Circuit is brought about by [SVD and Polar Decomposition](https://github.com/ADI-bot-png/Quantum-Hubb/blob/main/Important%20concept%20documents/Finalnail.md)  which breaks down a larger matrix transformation into its easier constituent to be applied about. On a larger scale , These form one of the important tricks in field of QML , where the features are scaled / compressed or encoded into more useful and efficient fields and spaces. 

Okay , now we have applied the Qubit through multiple gates , and then we have the vector space with different weights of each state , which on squared gives the total probability (for a normalized space) , but how do we measure it ? We measure it through the method of [Expectation values](https://github.com/ADI-bot-png/Quantum-Hubb/blob/main/Important%20concept%20documents/ExpectationValue.md) and getting them on [Projectors](https://github.com/ADI-bot-png/Quantum-Hubb/blob/main/Important%20concept%20documents/Projectors.md)


Projectors and expectation values operate as two halves of the same measurement pipeline—one isolates outcome probabilities, while the other aggregates them into a single statistical readout:

* **Projectors Extract Individual Probabilities ($\langle P_i \rangle$):** Evaluating the expectation value of a single orthogonal projector $P_i = \vert{}e_i\rangle\langle e_i\vert{}$ yields the exact Born's rule probability $p(i)$ of collapsing into basis state $\vert{}e_i\rangle$:

$$\langle P_i \rangle = \langle \psi \vert{} P_i \vert{} \psi \rangle = \vert{}\langle e_i \vert{} \psi \rangle\vert{}^2 = p(i)$$

Okay after all of this , the whole of working must be completed as a sequence of operations , where the qubits are represented by wires and the certain transformations are brought by co-ordinated entangling gates , and through different workflows that are brought into light through which speaks about [Quantum circuit Architecture](https://github.com/ADI-bot-png/Quantum-Hubb/blob/main/Important%20concept%20documents/Finalnail.md)

And hence we have covered the Introduction to this field about how circuits are formed and how we can actually manipulate qubits and then measure it to find the value based on matrix manipulations (matrix operations) to bring about the probabilistic approach of presenting any state in a quantum state 


## Travelling the Hilbert Space


Travelling the Hilbert space is the section where we take the things we know and try to explore the terrain of our point-of-interest as far and as recommended as possible. The topic of interest i have is in QML (Quantum Machine learning) and hence it leads to reading Research papers on this field , One of the foundational research papers on this field has been Circuit Centric Quantum Classifiers(arXiv:1804.00633 [quant-ph])  this paper talks about how Quantum models are actually possible and how Quantum machine learning can actually perform .

This paper , brought up a way , that showed the way to advances in QML and sowed the seed into the best of Quantum principles and Qubit representation. The paper discussed about Single-shot Qubit-Circuit Centric Quantum Classifiers and during its advent it was solely in purpose to run it on the , then-frinedly and available quantum technology .The paper itself is a Benchmark of CCQC against different models in Classical Ml and DL as well , Inspired by the idea , this is an attempt to strength-testing Quantum and Classical Machine learning Models on noisy datasets. This give us a overall view about how well each model is tuned to actually function and how these actually handle stress and at the same time , is quantum machine learning really reliable?

### The Datasets 

Our benchmark comprises of 4 working datasets , these datasets each are special in there own way and will be addressed shortly , the best part about it is every dataset is hard-wired for the model to limit at certain point , and even in complete feature engineering and pre-processing , the dataset has its own limit and this benchmark , rather than being an apple-to-apple fairness , is a all-u-can-run strength-tester. Addressing the datasets:- 

#### 📊 Benchmark Datasets & Structural Profiles

To evaluate how classical and quantum models behave across different data regimes, this benchmark spans four binary classification datasets ranging from high-dimensional acoustic spectra to noisy clinical records:

| Dataset | Shape ($N \times d$) | $N/d$ Ratio | Class Split | Primary Challenge |
| :--- | :---: | :---: | :---: | :--- |
| **Connectionist Bench (Sonar)** | $208 \times 60$ | **3.5** | 53% / 47% | Severe small-sample overfitting risk |
| **Pima Indians Diabetes** | $768 \times 8$ | **96.0** | 65% / 35% | High class overlap & missing clinical zeros |
| **UCI Heart Disease (Combined)** | $920 \times 13$ | **70.8** | 55% / 45% | Mixed categorical/numeric data & heavy `NaN`s |
| **Wisconsin Breast Cancer** | $569 \times 30$ | **19.0** | 63% / 37% | Multicollinearity across geometric features |

##### Dataset Notes
* **Sonar (`208 × 60`):** Classifies metal cylinders vs. rocks from 60 sequential sonar frequency bands. With an $N/d$ ratio of just **3.5**, unregularized networks memorize noise immediately—making it a strict stress test for parameter efficiency and L2/dropout regularization.
* **Pima Indians Diabetes (`768 × 8`):** Predicts diabetes onset from 8 diagnostic measurements. Biologically impossible `0` entries (e.g., `Glucose`, `Insulin`, `BMI`) require median imputation, while strong clinical overlap between positive and negative patients creates a natural accuracy ceiling around **~77%–78%**, making **ROC-AUC** essential.
* **UCI Heart Disease (`920 × 13`):** Combines four hospital cohorts with mixed numeric/categorical attributes and substantial missingness. Generic mean/mode imputation weakens physiological correlations, whereas multivariate imputation (`KNN` + regression) preserves the clinical signal needed for >81% accuracy.
* **Wisconsin Breast Cancer (`569 × 30`):** Distinguishes malignant vs. benign tumors using 30 cell-nucleus geometric features. Clean, continuous, and highly separable clusters allow well-regularized classical and quantum models to exceed **96% accuracy** and **0.99 ROC-AUC**.


### The Models

Rather than testing a single algorithm in isolation, this benchmark pits **classical industry baselines** against **four evolutionary tiers of Quantum Machine Learning (QML)**—tracing how quantum architectures evolve from early proof-of-concept circuits to modern hybrid and kernel-aligned models.

#### 🧠 Model Architectures & Progression

| Paradigm | Model | Core Mechanism | Role in Benchmark |
| :--- | :--- | :--- | :--- |
| **Classical** | **RBF SVM** | Radial Basis Function kernel with max-margin optimization | Smooth tabular titleholder |
| **Classical** | **XGBoost** | Regularized gradient-boosted decision trees | Axis-aligned tree titleholder |
| **Classical** | **MLP (`Shallow` & `Deep`)** | Dense neural networks with ReLU, Dropout & L2 weight decay | Parameter-matched neural baseline |
| **Quantum (Tier 1)** | **Single-Shot CCQC** | Amplitude/Angle encoding loaded once + `StronglyEntanglingLayers` | Early NISQ baseline; tests quadratic limits |
| **Quantum (Tier 2)** | **Re-Uploading CCQC** | Multi-layer affine rotations $\text{Rot}(w \cdot x + b)$ with superdense encoding | Breaks single-shot ceiling via Fourier expressivity |
| **Quantum (Tier 3)** | **Adaptive QSVM + Centroid** | Stratified Kernel-Target Alignment (KTA) + `SVC` & Prototype blend | Learns optimal Hilbert-space geometry |
| **Hybrid (Tier 4)** | **Hybrid QNN (`HQNN`)** | Classical compression (`Linear` + `Dropout` + `LayerNorm`) $\rightarrow$ Quantum core | Combines classical feature extraction with quantum entanglement |

##### Architectural Notes
* **Classical Baselines (`RBF SVM`, `XGBoost`, `MLPsha`, `MLPdeep`):** Establish the empirical performance ceiling on each dataset while exposing how parameter bloat (`MLPdeep`) fails on low-$N/d$ datasets like Sonar.
  
* **Single-Shot Pure CCQC (Tier 1):** Loads normalized features once into $n$ qubits ($2^n$ amplitudes) and measures $\langle Z_0 \rangle$. Serves as a historical baseline demonstrating how unit-sphere normalization and single-shot encoding underfit complex clinical boundaries.

* **Direct & Superdense Data Re-Uploading CCQC (Tier 2):** Eliminates the single-shot bottleneck by packing two features per qubit (`RY` + `RZ`) and repeating bounded affine rotations across multiple layers—unlocking universal function approximation without classical hidden layers.

* **Adaptive QSVM with Priority Centroid Blend (Tier 3):** Trains quantum feature scales via **50/50 stratified mini-batch Kernel-Target Alignment (KTA)** with full-dataset polish epochs, then combines an analytical `SVC` margin with a 2-state **Quantum Centroid** fidelity tie-breaker.

* **Hybrid Quantum-Classical Neural Network (Tier 4):** Uses regularized classical layers (`GELU`, `Dropout`, `LayerNorm`, residual skip-connections) to compress raw features into bounded rotation angles ($\le 0.70\text{ rad}$ to prevent $2\pi$ wrapping) before passing them into a multi-layer re-uploading quantum core. These vary in there core makeup so as to be hybrid in nature , not necessarily more or most efficient in nature


----


After getting the whole setup well ready , the test is run , and as discussed earlier , the unbalanced datasets need ROC-AUC score to judge the usability of model along with the very obvious train error / val error , where the validation scores are from the 5-fold Cross validation scores , the comparison is between 8 models across 4 datasets. These models are run across the datasets , these can be reffered by following this link for [Machine learning models](https://github.com/ADI-bot-png/Classic-ML/tree/main/mybenchmarkcodes) and this for [Quantum Machine Learning](https://github.com/ADI-bot-png/Quantum-Hubb/tree/main/benchmarkcodes) and the metrics are noted and produced as tables and as result as given below

### 📊 Master Benchmark Results

All results below reflect leakage-free **5-Fold Stratified Cross-Validation** across identical feature-engineering and preprocessing pipelines.

#### 1. Trainable Parameter Count

| Dataset | SVM-RBF | XGBoost | MLPsha | MLPdeep | CCQC | CCQCmod | Adaptive QSVM | Hybrid QNN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sonar** | 115 | 836 | 125 | ---- | 91 | 97 | 238 | ---- |
| **Pima Indians Diabetes** | 294 | 462 | 201 | 225 | 73 | 145 | 331 | 295 |
| **UCI Heart Disease** | 403 | 484 | 460 | 361 | 61 | 76 | 466 | 793 |
| **Wisconsin Breast Cancer** | 96 | 406 | 417 | 401 | 61 | 121 | 196 | 603 |

#### 2. Validation ROC-AUC Scores

| Dataset | SVM-RBF | XGBoost | MLPsha | MLPdeep | CCQC | CCQCmod | Adaptive QSVM | Hybrid QNN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sonar** | 0.9037 | **0.9317** | 0.9091 | ---- | 0.7110 | 0.8619 | 0.9146 | ---- |
| **Pima Indians Diabetes** | 0.8440 | 0.8181 | 0.8067 | 0.8101 | 0.7430 | 0.8078 | 0.8302 | **0.8471** |
| **UCI Heart Disease** | **0.8975** | 0.8638 | 0.8890 | 0.8950 | 0.8497 | 0.8790 | 0.8709 | 0.8840 |
| **Wisconsin Breast Cancer** | 0.9938 | 0.9930 | **0.9957** | **0.9957** | 0.7924 | 0.9920 | 0.9910 | 0.9937 |

#### 3. Train / Validation Error (`1 - Accuracy`)

| Dataset | SVM-RBF | XGBoost | MLPsha | MLPdeep | CCQC | CCQCmod | Adaptive QSVM | Hybrid QNN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sonar** | **0.0302 / 0.1212** | 0.0097 / 0.1821 | 0.1265 / 0.1429 | ---- | 0.2019 / 0.2890 | 0.1599 / 0.2115 | 0.0048 / 0.1777 | ---- |
| **Pima Indians Diabetes** | **0.1971 / 0.2013** | 0.2020 / 0.2345 | 0.2215 / 0.2208 | 0.2101 / 0.2338 | 0.2773 / 0.3022 | 0.2415 / 0.2539 | 0.2194 / 0.2292 | 0.2158 / 0.2344 |
| **UCI Heart Disease** | **0.1299 / 0.1696** | 0.1817 / 0.2093 | 0.1870 / 0.2000 | 0.1435 / 0.1783 | 0.2038 / 0.2174 | 0.1943 / 0.1989 | 0.1476 / 0.1946 | 0.1606 / 0.1837 |
| **Wisconsin Breast Cancer** | 0.0165 / 0.0550 | 0.0132 / 0.0965 | 0.0198 / 0.0263 | **0.0154 / 0.0175** | 0.2148 / 0.2284 | 0.0373 / 0.0422 | 0.0185 / 0.0422 | 0.0088 / 0.0228 |

> *Note: `MLPdeep` and `Hybrid QNN` are omitted (`----`) on Sonar ($208 \times 60$, $N/d = 3.5$) due to severe small-sample overparameterization.*

### 🔑 Key Benchmark Takeaways
* **Classical Titleholders Still Lead on Tabular Geometry:** `SVM-RBF` and `MLPdeep` achieve the lowest overall validation errors across tabular datasets because Euclidean kernels and ReLU networks partition tabular feature spaces natively without periodic angle constraints.
* **Data Re-Uploading (`CCQCmod`) Breaks the Single-Shot Ceiling:** Replacing single-shot encoding (`CCQC`) with bounded superdense affine re-uploading cuts validation error across every dataset—most notably dropping Breast Cancer error from `22.84%` down to `4.22%` (`0.9920` ROC-AUC) using just `121` parameters.
* **Kernel-Target Alignment & Hybrid QNNs Close the Gap:** Stratified KTA with a `SVC` + `Quantum Centroid` blend (`Adaptive QSVM`) and regularized `Hybrid QNN` models achieve near-classical parity on Breast Cancer (`97.72%` accuracy, `0.9937` ROC-AUC) and surpass classical `SVM-RBF` in probability ranking (`0.8471` ROC-AUC) on Pima Indians Diabetes.




