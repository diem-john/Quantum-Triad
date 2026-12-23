---
title: "BarbeQ: Problem Formulation and Proposed Methodology"
subtitle: "Manuscript working draft — Sections III and IV"
---

# III. Problem Formulation and Benchmark

BarbeQ addresses the problem of forecasting bus-level vulnerability in a typhoon-exposed distribution network and identifying topological islanding candidates under uncertain risk estimates. The objective is to learn a causal spatiotemporal representation of weather exposure and network structure, enhance that representation using a topology-conditioned quantum fidelity kernel, and propagate measurement-derived uncertainty into a contingency analysis. The proposed formulation is evaluated on synthetic vulnerability labels and a geographically mapped benchmark rather than observed utility outage records. Accordingly, a predicted hazardous bus denotes an elevated modeled vulnerability, not a confirmed failure or a switching instruction.

## A. Distribution-network representation

The distribution network is represented as a fixed, undirected radial graph $\mathcal G=(\mathcal V,\mathcal E)$ with $N=33$ buses, rooted at substation Bus 1. The set $\mathcal E$ contains the 32 normally active branches; three documented switchable ties are treated as normally open. Let $R_{ij}$ and $X_{ij}$ be the repository's branch resistance and reactance parameters. The physical adjacency and its graph-learning counterpart are

$$
 A_{ij}=\begin{cases}1,&\{i,j\}\in\mathcal E,\\0,&\mathrm{otherwise},\end{cases}
 \qquad \widetilde{\mathbf A}=\mathbf A+\mathbf I_N. \qquad (1)
$$

The bidirectional representation contains 64 directed physical edges. Adding one self-loop per bus yields 97 directed attention edges in $\widetilde{\mathbf A}$. The self-loops are included only in the learning model; the original physical graph is retained for the contingency analysis.

Each bus is assigned a deterministic geographic position $(\lambda_i,\phi_i)$ (longitude and latitude) by linear interpolation along the four feeder arms between fixed anchors. The substation is placed at $120.4400^{\circ}$E, $23.4800^{\circ}$N in the Chiayi study region. Fig. 1(a) depicts the actual synthetic geometry used in the implementation. It is not intended to reproduce an existing surveyed feeder or the precise coastline.

![Fig. 1. Benchmark construction: (a) deterministic geographic embedding of the active IEEE-33 radial network, normally-open documented ties and coastal-exposure proxy; (b) four observed 3-h samples, from 9 h before the origin through the origin, predicting a vulnerability proxy at a 6-h lead.](figures/fig01_benchmark.png){width=6.4in}

## B. Typhoon exposure and causal spatiotemporal tensor

Let $t$ denote a prediction origin on a uniform temporal grid with cadence $\Delta t=3$ h. The storm center is denoted by $(\lambda_c(t),\phi_c(t))$ and its track-derived maximum wind speed by $V_{\max}(t)$ in m/s. Track coordinates and bus positions are expressed in radians for the great-circle calculation. Defining

$$
 a_i(t)=\sin^2\!\left(\frac{\phi_c(t)-\phi_i}{2}\right)
 +\cos\phi_c(t)\cos\phi_i
 \sin^2\!\left(\frac{\lambda_c(t)-\lambda_i}{2}\right), \qquad (2)
$$

the distance between Bus $i$ and the storm center is

$$
 d_i(t)=2R_E\arcsin\!\left(\sqrt{\operatorname{clip}(a_i(t),0,1)}\right),
 \qquad (3)
$$

where $R_E=6371$ km. Historical wind values are interpreted in knots and converted by the factor 0.51444; the historical timestamp interpretation as UTC and the wind units remain source assumptions requiring confirmation.

The local hazard field is approximated with a Rankine-type vortex. Specifically, with radius of maximum wind $r_m=30$ km and exterior decay exponent $\xi=0.5$,

$$
 v_i(t)=V_{\max}(t)
 \begin{cases}
 d_i(t)/r_m, & 0\le d_i(t)\le r_m,\\
 (r_m/d_i(t))^{\xi}, &d_i(t)>r_m.
 \end{cases}
 \qquad (4)
$$

The formulation provides an idealized spatial wind field conditioned on track intensity. It does not resolve orography, rain, gust structure, conductor loading, or other local failure mechanisms. The static coastal-exposure score is

$$
 c_i=\operatorname{clip}\!\left(1-
 \frac{\lambda_i-\lambda_{\mathrm{coast}}}{\lambda_1-\lambda_{\mathrm{coast}}},0,1\right),
 \qquad (5)
$$

using longitudes in degrees with $\lambda_{\mathrm{coast}}=120.15^{\circ}$E and $\lambda_1=120.44^{\circ}$E. The score is a dimensionless proxy; higher values indicate greater proximity to this longitudinal reference, not measured inundation probability.

The lookback contains $T=4$ aligned observations at $t_\tau=t-(T-1-\tau)\Delta t$, $\tau=0,\ldots,T-1$. The window-level change in local wind is

$$
 \Delta v_i(t)=v_i(t)-v_i(t-3\Delta t). \qquad (6)
$$

The four-dimensional physical observation vector and the input tensor for one snapshot are

$$
 \mathbf x_{i,\tau}(t)=
 [v_i(t_\tau),\Delta v_i(t),d_i(t_\tau),c_i]^\top ,
 \quad
 \mathbf X(t)\in\mathbb R^{N\times T\times4}. \qquad (7)
$$

The wind change and static exposure are repeated along the four observed positions. No inputs are taken from times after $t$. For each feature $j$, fixed lower and upper bounds $(l_j,u_j)$ are used to produce bounded angles:

$$
 \theta_{i,\tau,j}(t)=
 -\pi+2\pi\frac{\operatorname{clip}(x_{i,\tau,j}(t),l_j,u_j)-l_j}{u_j-l_j}.
 \qquad (8)
$$

The four bound pairs are $(0,70)$ m/s, $(-20,20)$ m/s, $(0,500)$ km, and $(0,1)$, respectively. Denote the resulting angle tensor by $\boldsymbol\Theta(t)\in[-\pi,\pi]^{33\times4\times4}$. A separate fit-only standardization of these angles supplies the classical graph backbone, while the quantum pathways retain the bounded angle representation.

## C. Six-hour vulnerability proxy

The binary learning target is derived from a future vulnerability score at $t_h=t+2\Delta t$, corresponding to a 6-h forecast horizon. A deterministic storm- and timestamp-seeded Gaussian perturbation is introduced to the target wind, independently of the quantum noise experiment:

$$
 \overline v_i(t_h)=\max\{0,v_i(t_h)+\varepsilon_i(t_h)\},
 \quad \varepsilon_i(t_h)\sim\mathcal N(0,3^2\,\mathrm{m^2/s^2}). \qquad (9)
$$

The piecewise synthetic fragility score is defined by

$$
 f(v)=\begin{cases}
 0.02,& v<15,\\
 0.02+0.04(v-15),&15\le v<30,\\
 \min\{0.95,0.62+0.03(v-30)\},&v\ge30.
 \end{cases}\qquad (10)
$$

Wind $v$ in (10) is measured in m/s. To represent duration-dependent exposure, a nonnegative fatigue counter $F_i$ increases by one for each observation with unperturbed wind at least 17 m/s and otherwise decreases by one. It resets at a new storm or after a cadence discontinuity:

$$
 F_i(s)=\max\{0,F_i(s-\Delta t)+2\mathbb 1[v_i(s)\ge17]-1\},
 \qquad \varphi_i(s)=\min\{0.30,0.05F_i(s)\}. \qquad (11)
$$

The combined future risk proxy and its binary label are then

$$
 \begin{aligned}
 \mathcal R_i(t_h)&=f(\overline v_i(t_h))+0.40c_i+\varphi_i(t_h),\\
 y_i(t)&=\mathbb 1[\mathcal R_i(t_h)\ge0.43].
 \end{aligned}\qquad (12)
$$

Here $y_i=1$ indicates a high-vulnerability proxy. The adopted threshold is 0.43 and was frozen before the subsequent experiments. In particular, it differs from the classifier decision threshold of 0.5 and from the conformal miscoverage parameter. Since the additive quantity $\mathcal R_i$ can exceed unity, it must not be interpreted as a calibrated failure probability. Only the observations up to the prediction origin form the model inputs; the future track and synthetic score are used solely to construct the target.

## D. Dataset and learning objective

A valid origin is located within the specified Taiwan-region bounds ($21$–$26^{\circ}$N, $118$–$123^{\circ}$E), and the complete observed and forecast sequence must remain within one event with no temporal gaps. All eligible historical origins are retained. The resulting benchmark comprises 137 historical storms, 1,047 snapshots and 34,551 bus-level binary labels, as reported in Table I. The Typhoon Danas collection is kept separately. Storm identifiers, not independent bus rows, determine the frozen event-wise partitioning.

**TABLE I. Frozen candidate-v3 partition counts.**

| Partition | Storms | Snapshots | Bus labels | Positive labels | Positive (%) |
|:---|---:|---:|---:|---:|---:|
| Training | 82 | 665 | 21,945 | 3,450 | 15.72 |
| Validation | 21 | 143 | 4,719 | 673 | 14.26 |
| Calibration | 14 | 83 | 2,739 | 207 | 7.56 |
| Historical assessment | 20 | 156 | 5,148 | 732 | 14.22 |
| Danas (separate) | 1 | 11 | 363 | 144 | 39.67 |

The learning task is to estimate scores $\widehat{\mathbf p}(t)\in[0,1]^N$ from past observations and the fixed graph, and subsequently to construct uncertainty sets $\Gamma_i(t)$:

$$
 \widehat{\mathbf p}(t)=\mathcal F(\boldsymbol\Theta(t),\widetilde{\mathbf A};\boldsymbol\omega),
 \qquad \Gamma_i(t)\subseteq\{0,1\}. \qquad (13)
$$

The network parameters $\boldsymbol\omega$ are learned only from the specified fit partition. Calibration data are excluded from network fitting, feature scaling, landmark selection, feature-map alignment and measurement-head fitting. The assessment data were first exposed to the original Phase 10 architecture; subsequent kernel-development experiments on the training storm set do not constitute independent reconfirmation. The downstream quantum readout and walk evaluation consequently use a descriptive, previously exposed assessment cohort.

# IV. Proposed BarbeQ Methodology

The proposed methodology couples a conventional spatiotemporal graph backbone with quantum-derived representations and downstream quantum measurement and evolution. The central component is the interacting, topology-conditioned quantum fidelity kernel of Branch B. Branch A provides complementary fixed quantum expectation features, whereas a normalized polynomial kernel provides a classical comparison and a second learnable mixture component. Fig. 2 summarizes the final architecture. The two quantum branches are evaluated alongside the same causal graph features; the kernel is not substituted directly for the physical adjacency.

![Fig. 2. Final BarbeQ architecture. Phase 15 uses a classical graph backbone, Branch A expectations and two Branch B feature maps in adaptive residual fusion. Phase 16 reuses the frozen fused representation for quantum-output conformal prediction, then applies six-qubit CTQW to measurement-derived scenario graphs. The original classifier remains a comparison pathway.](figures/fig02_architecture.png){width=6.4in}

## A. Spatiotemporal graph learning backbone

For each outer fit group, let $\mu_j,\sigma_j$ be the fit-only mean and scale of feature angle $j$. The standardized input to the conventional backbone is $\mathbf s_{i,\tau}=(\boldsymbol\theta_{i,\tau}-\boldsymbol\mu)\oslash\boldsymbol\sigma$, with StandardScaler's unit-scale convention for constant columns. A one-dimensional temporal convolution with 16 output channels, kernel width three and unit zero padding is followed by batch normalization and ReLU:

$$
 \mathbf u_{i,\tau}=\operatorname{ReLU}\!\left[\operatorname{BN}\!\left(
 \mathbf b_c+\sum_{r=-1}^{1}\mathbf W_{c,r}\mathbf s_{i,\tau+r}
 \right)\right]\in\mathbb R^{16}. \qquad (14)
$$

All convolution positions are contained within the already observed window (out-of-window positions are zero). The two-head graph-attention layer aggregates neighboring buses at each observed time, including the focal bus. For each head $m\in\{1,2\}$, define $\mathbf q_{i,\tau}^{(m)}=\mathbf W_g^{(m)}\mathbf u_{i,\tau}$ and neighbor set $\widetilde{\mathcal N}(i)=\{j:\widetilde A_{ij}=1\}$. Using learned source and destination attention vectors, the logits and normalized coefficients are

$$
 \begin{aligned}
 e_{ij,\tau}^{(m)} &= \operatorname{LeakyReLU}_{0.2}\left[
 (\mathbf a_d^{(m)})^\top\mathbf q_{i,\tau}^{(m)}+
 (\mathbf a_s^{(m)})^\top\mathbf q_{j,\tau}^{(m)}\right],\\
 \beta_{ij,\tau}^{(m)}&=\frac{\exp(e_{ij,\tau}^{(m)})}
 {\sum_{k\in\widetilde{\mathcal N}(i)}\exp(e_{ik,\tau}^{(m)})}.
 \end{aligned}\qquad (15)
$$

The 32-channel output after concatenation and activation is

$$
 \mathbf g_{i,\tau}=\operatorname{ELU}\left[
 \mathop{\Vert}_{m=1}^{2}\sum_{j\in\widetilde{\mathcal N}(i)}
 \beta_{ij,\tau}^{(m)}\mathbf q_{j,\tau}^{(m)}+\mathbf b_g\right]. \qquad (16)
$$

Attention coefficient dropout is used during training, omitted in (16) for clarity. Earlier attention-prior variants were investigated separately; the final Phase 15 model sets kernel attention strength to zero and integrates the quantum features through the residual mechanism described below.

A bidirectional LSTM processes each bus's sequence $\mathbf g_{i,0:T-1}$. If $H$ denotes the fitted LSTM hidden width in each direction, its concatenated hidden state is $\mathbf r_{i,\tau}=[\overrightarrow{\mathbf r}_{i,\tau};\overleftarrow{\mathbf r}_{i,\tau}]\in\mathbb R^{2H}$. A learned temporal attention layer produces a local graph representation:

$$
 \begin{aligned}
 \ell_{i,\tau}&=\mathbf w_t^\top\tanh(\mathbf W_t\mathbf r_{i,\tau}+\mathbf b_t)+b_t',\\
 \alpha_{i,\tau}&=\frac{\exp(\ell_{i,\tau})}{\sum_{u=0}^{T-1}\exp(\ell_{i,u})},\\
 \mathbf h_i&=\sum_{\tau=0}^{T-1}\alpha_{i,\tau}\mathbf r_{i,\tau}.
 \end{aligned}\qquad (17)
$$

The backward recurrent direction sees only the four already observed times and therefore does not access the forecast interval. The neural architecture and nominal parameter budget are matched across the kernel ablations; $H$ and other graph hyperparameters are inherited from the corresponding previously selected fit-group anchor.

## B. Branch A: quantum expectation representation

At each observed time, Branch A transforms the four bounded angles into four half-span encoding angles $\vartheta_{i,\tau,j}=(\theta_{i,\tau,j}+\pi)/4 \in[0,\pi/2]$. Define the data upload and the two fixed Euler-rotation layers:

$$
 U_X(\boldsymbol\vartheta)=\bigotimes_{j=0}^{3}R_X(\vartheta_j),\qquad
 L_l=\bigotimes_{j=0}^{3} R_Z(c_{lj}) R_Y(b_{lj}) R_Z(a_{lj}). \qquad (18)
$$

The Euler coefficients $(a_{lj},b_{lj},c_{lj})$ are a fixed realization of standard normal values using seed 42; they are not learned by neural backpropagation. Let $C_l$ denote the **ordered** sequence of four CNOTs with controls $j=0,1,2,3$ and targets $(j+l+1)\bmod4$, for $l=0,1$. Gate products are understood to act from right to left. The four-qubit state is

$$
 |\psi_A(\boldsymbol\vartheta)\rangle =
 C_1L_1U_X(\boldsymbol\vartheta)C_0L_0U_X(\boldsymbol\vartheta)|0\rangle^{\otimes4}.
 \qquad (19)
$$

The second $U_X$ constitutes a data-reuploading step. The measured or simulated local Pauli-$Z$ expectations and the concatenated history features are

$$
 \begin{aligned}
 a_{i,\tau,j}&=\langle\psi_A|Z_j|\psi_A\rangle,\\
 \mathbf A_i&=\mathop{\Vert}_{\tau=0}^{3}[a_{i,\tau,0},\ldots,a_{i,\tau,3}]
 \in\mathbb R^{16}.
 \end{aligned}\qquad (20)
$$

Unlike Branch B, (20) is a nonlinear feature map and does not compute pairwise state fidelities. Its matched four-output classical control uses $\sin(\vartheta_j)$ for each observed feature; its zero ablation preserves the architecture while removing data-dependent contribution from the branch. The Phase 16 implementation obtains the ideal expectations from CUDA-Q state-vector probabilities.

## C. Branch B: topology-conditioned quantum fidelity kernel

### 1) Topology-aware trajectory descriptor

A rooted graph descriptor injects upstream and downstream information into the kernel without modifying the GAT adjacency. For any two buses on the radial tree, define the path-distance proxy

$$
 d^{\mathcal G}_{ij}=\sum_{(u,v)\in\operatorname{path}(i,j)}
 \sqrt{R_{uv}^{2}+X_{uv}^{2}}. \qquad (21)
$$

This is a sum of branch impedance magnitudes, not the magnitude of the summed complex impedance or a power-flow solution. Let $\mathcal U_i$ and $\mathcal D_i$ denote strict ancestors and strict descendants of Bus $i$. For a nonempty set $\mathcal S$, define the normalized inverse-distance weighted wind-angle mean, with $w_i=\theta_{i,\tau,0}$:

$$
 m_i(\mathcal S;\tau)=
 \frac{\sum_{j\in\mathcal S}w_j/d^{\mathcal G}_{ij}}
 {\sum_{j\in\mathcal S}1/d^{\mathcal G}_{ij}},\qquad
 m_i(\varnothing;\tau)=w_i. \qquad (22)
$$

For immediate children the same formula reduces to inverse branch-impedance weighting. The parent wind $w_{p(i)}$ is defined as $w_i$ at the root. With $\mathcal C_i$ the immediate child set, the four coordinates are

$$
 \mathbf z_{i,\tau}=\left[
 \begin{array}{c}
 m_i(\mathcal U_i;\tau)\\
 m_i(\mathcal D_i;\tau)\\
 (w_{p(i)}-m_i(\mathcal C_i;\tau))/2\\
 \pi(2|\mathcal D_i|/(N-1)-1)
 \end{array}\right]\in[-\pi,\pi]^4. \qquad (23)
$$

The descriptor is clipped to the angle bounds and assembled into the four-step history $\mathbf Z_i=[\mathbf z_{i,0},\ldots,\mathbf z_{i,3}]^\top$. As illustrated in Fig. 3, the first two coordinates capture the location of bus wind exposure relative to its upstream and downstream network, the third measures local directional contrast, and the fourth represents static rooted-tree extent. Only the wind angle at an observed time and the fixed topology enter the descriptor. The local and non-root-relabelled (scrambled) descriptors are retained as negative or structural controls. All topology-based quantum and classical kernels consume the same descriptor.

![Fig. 3. Branch B descriptor for the illustrated focal Bus 6: upstream and downstream context are determined by the rooted active tree. Dashed schematic paths omit intermediate buses, not active edges. The static descendant-count coordinate is repeated in the descriptor but uploaded once in the quantum circuit.](figures/fig03_topology_descriptor.png){width=6.4in}

### 2) Interacting four-qubit quantum feature map

Let $u_{\tau,j}=z_{\tau,j}/\pi$ and let $\boldsymbol\eta=(s_0,s_1,s_2,s_3,b_{01},b_{02},b_{03},b_{13})$ denote the eight selected circuit scale parameters. Define $R_P(\gamma)=\exp(-\mathrm i\gamma P/2)$ for Pauli operator $P$, and $R_{ZZ}^{(j,k)}(\gamma)=\exp(-\mathrm i\gamma Z_jZ_k/2)$. For each chronological upload, the local rotations are

$$
 D_\tau(\mathbf u;\mathbf s)=
 \bigotimes_{j\in\mathcal J_\tau}
 R_Z\!\left(\frac{\pi s_j u_{\tau,j}}{2}\right)
 R_Y\!\left(\frac{\pi s_j(u_{\tau,j}+1)}{2}\right),
 \qquad (24)
$$

where $\mathcal J_0=\{0,1,2,3\}$, and $\mathcal J_\tau=\{0,1,2\}$ for $\tau>0$; the omitted wire receives the identity. Thus, the three dynamic coordinates are reuploaded and the static fourth coordinate is rotated only in the first upload. The interaction block is

$$
 \begin{aligned}
 E_\tau(\mathbf u;\mathbf b)&=
 \prod_{(j,k)\in\mathcal P}R_{ZZ}^{(j,k)}
 (2b_{jk}u_{\tau,j}u_{\tau,k}),\\
 \mathcal P&=\{(0,1),(0,2),(0,3),(1,3)\}.
 \end{aligned}\qquad (25)
$$

The interaction gates are diagonal and commute within a block; the order of chronological uploads is still essential. The prepared trajectory state is

$$
 |\psi_B(\mathbf Z;\boldsymbol\eta)\rangle=
 [E_3D_3][E_2D_2][E_1D_1][E_0D_0]|0\rangle^{\otimes4}.
 \qquad (26)
$$

Each production feature-state preparation has 26 single-wire logical rotations and 16 logical $ZZ$ rotations. A logical $R_{ZZ}$ is implemented in CUDA-Q by CNOT, $R_Z$, CNOT; counts refer to logical operations, not hardware-transpiled depth. Fig. 4 contrasts the independently executed A and B circuits. The Branch B separable control sets $b_{jk}=0$ and omits the interaction gates. No quantum circuit gradient is used to train the graph model.

![Fig. 4. Quantum feature circuits (logical block notation). (a) Branch A uses RX half-span encoding, fixed Euler rotations and ordered CNOT layers with different target offsets; the expectation circuit is repeated separately for each of four time positions. (b) Branch B applies RY/RZ and the indicated RZZ pairs at each of four chronological uploads. The Euler block in (a) denotes chronological RZ, RY, RZ. The gate schematic is not a device-transpiled circuit.](figures/fig04_circuits.png){width=6.4in}

### 3) Quantum fidelity and classical kernel controls

The ideal pairwise fidelity kernel compares two independently prepared states:

$$
 K_Q(\mathbf Z,\mathbf Z')=
 |\langle\psi_B(\mathbf Z')|\psi_B(\mathbf Z)\rangle|^2
 =\operatorname{Tr}(\rho_{\mathbf Z}\rho_{\mathbf Z'}),
 \qquad (27)
$$

where $\rho_{\mathbf Z}=|\psi_B(\mathbf Z)\rangle\langle\psi_B(\mathbf Z)|$. Equivalently, in the noiseless compute–uncompute formulation,

$$
 K_Q(\mathbf Z,\mathbf Z')=
 |\langle0^{\otimes4}|U_B^\dagger(\mathbf Z')U_B(\mathbf Z)|0^{\otimes4}\rangle|^2.
 \qquad (28)
$$

The ideal kernel is positive semidefinite because it is the Hilbert–Schmidt inner product of density operators, with diagonal elements equal to one. The primary ideal simulator implementation computes state overlaps, not a claimed hardware-measured Gram matrix. The noisy compute–uncompute survival probability discussed in Section IV-E is a distinct quantity and is not automatically a positive semidefinite kernel.

To evaluate whether the interacting quantum map offers incremental value, classical kernels use the same flattened standardized trajectory vector $\mathbf v$ and the same fit-only landmark roster. Let $\mathbf a(\mathbf Z)=\mathbf v(\mathbf Z)\odot\operatorname{tile}(\mathbf s_c,4)$, where $\mathbf s_c$ contains four channel scales; let $\widetilde{\mathbf a}=[\mathbf a^\top,\zeta]^\top$. The RBF and polynomial alternatives are

$$
 \begin{aligned}
 K_R(\mathbf Z,\mathbf Z')&=\exp[-\gamma\|\mathbf a(\mathbf Z)-\mathbf a(\mathbf Z')\|_2^2/16],\\
 K_P(\mathbf Z,\mathbf Z')&=
 \left(\frac{\widetilde{\mathbf a}(\mathbf Z)^\top\widetilde{\mathbf a}(\mathbf Z')}
 {\|\widetilde{\mathbf a}(\mathbf Z)\|_2\|\widetilde{\mathbf a}(\mathbf Z')\|_2}\right)^2 .
 \end{aligned}\qquad (29)
$$

The parameter $\gamma>0$ is the RBF scale and $\zeta>0$ is the polynomial augmentation constant. The normalized polynomial map is the complementary second kernel in the final hybrid. A standardized linear-coordinate feature control and the separable quantum kernel provide additional alternatives.

### 4) Fit-only landmark construction and kernel alignment

Rather than constructing a full training-set Gram matrix for neural inference, BarbeQ uses a bank of $L=16$ landmark histories. In each fit group, flatten and standardize the candidate histories using only the group's training rows. If $\mathbf v_a$ denotes the standardized vector of candidate $a$, select the first landmark nearest the fit mean and then use deterministic maximin coverage:

$$
 \begin{aligned}
 j_1&=\arg\min_a\|\mathbf v_a\|_2^2,\\
 j_l&=\arg\max_{a\notin\{j_1,\ldots,j_{l-1}\}}
 \min_{k<l}\|\mathbf v_a-\mathbf v_{j_k}\|_2^2 .
 \end{aligned}\qquad (30)
$$

The selected landmarks are stored as original bounded histories, not standardized quantum inputs. A separate balanced alignment sample is drawn from only fit rows, using up to 64 examples per class (equal count in both classes, limited by class availability). Class-conditional sampling gives each observed row weight inversely proportional to its storm's count in that class. For a sample of $m$ vectors with binary label vector $\mathbf y$, define $\mathbf J=\mathbf I_m-\mathbf 1\mathbf 1^\top/m$, $\mathbf v_y=\mathbf J(2\mathbf y-\mathbf 1)$, and $\mathbf K_c=\mathbf J\mathbf K\mathbf J$. The centered label-alignment objective is

$$
 \mathcal A(\mathbf K,\mathbf y)=
 \frac{\mathbf v_y^\top\mathbf K_c\mathbf v_y}
 {\|\mathbf K_c\|_F\,\|\mathbf v_y\|_2^2}.
 \qquad (31)
$$

A zero denominator is assigned objective zero. Each kernel family receives 24 deterministic derivative-free trials: one reference evaluation, seven bounded log-uniform samples and sixteen single-coordinate perturbations of the incumbent. Interacting-quantum scales are bounded in $[0.25,2]$; the separable map searches four local scales only. The classical families search five parameters in $[0.25,4]$. The chosen parameters maximize (31) within this finite search, without observing outer labels. This is a matched objective-evaluation budget, not an assertion of equal wall-clock resources or identical functional expressiveness.

For each family $F$, form the landmark Gram matrix $\mathbf W_F=[K_F(\boldsymbol\ell_j,\boldsymbol\ell_k)]_{j,k=1}^{L}$ and query vector $\mathbf k_F(\mathbf Z)=[K_F(\mathbf Z,\boldsymbol\ell_1),\ldots,K_F(\mathbf Z,\boldsymbol\ell_L)]^\top$. For eigendecomposition $\mathbf W_F=\mathbf V_F\boldsymbol\Lambda_F\mathbf V_F^\top$, define the regularized feature map

$$
 \begin{aligned}
 \mathbf M_F &=\mathbf V_F[\max(\boldsymbol\Lambda_F,0)+\lambda I]^{-1/2}\mathbf V_F^\top,\\
 \mathbf B_{F,i}&=\mathbf M_F\mathbf k_F(\mathbf Z_i)\in\mathbb R^{16},
 \qquad \lambda=0.05.
 \end{aligned}\qquad (32)
$$

Here the maximum is applied to eigenvalues (clipping only numerical negative values after the PSD check). The ridge term stabilizes the inverse square root. The ideal bank, fitted parameters and whitening are frozen for all Phase 15 mixture variants and noisy inference; assessment data are never used to update the bank. For $n$ query histories, the query-to-bank representation requires $nL$ similarities after bank construction rather than an $n\times n$ Gram matrix; this is a feature-bank accounting identity, not a demonstrated quantum complexity advantage.

## D. Adaptive hybrid quantum–classical fusion and training

The graph representation $\mathbf h_i\in\mathbb R^{2H}$ is supplemented by the two quantum-related feature pathways. Branch B provides $\mathbf B_{Q,i}$ and $\mathbf B_{P,i}$ from (32), while Branch A supplies $\mathbf A_i$. Independent bias-free projections $\mathbf P_A,\mathbf P_Q,\mathbf P_P$ map the three 16-dimensional vectors to $\mathbb R^{2H}$. The mixture weight and branch gates are computed **only** from the graph representation:

$$
 \begin{aligned}
 w_i&=\sigma(\mathbf w_m^\top\mathbf h_i+b_m),\\
 [g_{A,i},g_{B,i}]^\top&=\sigma(\mathbf W_b\mathbf h_i+\mathbf b_b).
 \end{aligned}\qquad (33)
$$

Here $\sigma$ denotes the logistic sigmoid. The proposed fused hidden vector is

$$
 \begin{aligned}
 \mathbf h_{f,i}=\mathbf h_i+g_{A,i}\mathbf P_A\mathbf A_i
 +g_{B,i}\big[w_i\mathbf P_Q\mathbf B_{Q,i}
 +(1-w_i)\mathbf P_P\mathbf B_{P,i}\big].
 \end{aligned}\qquad (34)
$$

Unlike a fixed weighted average of the raw features, (34) supports sample-dependent residual contributions from each pathway while retaining the original graph signal. The duplicated-slot controls use the same quantum or classical kernel in both B slots, whereas the equal-weight control fixes $w_i=0.5$. The nominal projection widths, gates, training schedule and initial parameter tensors match across models, even when a zero or fixed slot is inactive. Learned scalar weights describe mixing behavior, but are not causal attributions because the projection norms differ.

A two-layer classifier with dropout, ReLU and final sigmoid yields the original frozen graph score:

$$
 \widehat p_i=\sigma\left[\mathbf w_o^\top
 \operatorname{ReLU}(\mathbf W_o\mathbf h_{f,i}+\mathbf b_o)+b_o'\right].
 \qquad (35)
$$

The expression describes evaluation without dropout. With fit-group counts $n_+$ and $n_-$ and selected class-weight exponent $\nu$, the positive-class weight is $\kappa=(n_-/n_+)^{\nu}$. The fitted model minimizes mean weighted binary cross entropy,

$$
 \mathcal L(\boldsymbol\omega)=
 -\frac1{n}\sum_{a=1}^{n}\left[
 \kappa y_a\log\widehat p_a+(1-y_a)\log(1-\widehat p_a)\right],
 \qquad (36)
$$

where $a$ indexes fit bus-snapshot labels. Adam uses the fit-group learning rate, batch size 32, 30 epochs and weight decay $10^{-4}$. The ideal primary model uses frozen ideal features; an alternating ideal/noisy feature-augmentation variant is investigated separately. The model comparison uses four storm-disjoint outer folds and three inner folds, retained matched seeds 42, 43 and 44, and 25%, 50%, 75% and 100% of the available outer fit storms. Thresholds selected from inner out-of-fold scores maximize F2 within that fit scope; the fixed 0.5 threshold is also reported. Final Phase 16 downstream experiments use only the three frozen full-availability outer-fold-0 adaptive quantum–polynomial checkpoints.

## E. Simulated quantum noise and finite-shot kernel estimation

The developmental noise studies propagate logical channels on the quantum feature-map circuits while freezing learned graph weights, bank parameters, ideal landmark whitening and threshold choices. The primary Phase 15 moderate profile uses total nonidentity Pauli errors $p_1=0.005$ for one-wire logical operations and $p_2=0.02$ for two-wire logical operations, amplitude damping $\gamma_d=0.005$, phase-flip probability $p_z=0.005$ on touched wires and symmetric computational-basis readout flips $p_r=0.02$.

For an $r$-wire operation ($r=1$ or $2$), the local Pauli depolarizing channel is

$$
 \mathcal D_{p,r}(\rho)=(1-p)\rho+
 \frac{p}{4^r-1}\sum_{P\in\mathcal P_r,\,P\ne I} P\rho P^\dagger .
 \qquad (37)
$$

Here $\mathcal P_r$ is the $r$-qubit Pauli product set; $p$ is the total probability of a nonidentity error. For amplitude damping on a touched wire, the Kraus operators are

$$
 E_0=\begin{bmatrix}1&0\\0&\sqrt{1-\gamma_d}\end{bmatrix},\qquad
 E_1=\begin{bmatrix}0&\sqrt{\gamma_d}\\0&0\end{bmatrix},
 \quad \mathcal A_{\gamma_d}(\rho)=\sum_{k=0}^{1}E_k\rho E_k^\dagger. \qquad (38)
$$

The phase-flip and bit-flip maps are

$$
 \begin{aligned}
 \mathcal Z_{p_z}(\rho)&=(1-p_z)\rho+p_z Z\rho Z,\\
 \mathcal X_{p_r}(\rho)&=(1-p_r)\rho+p_r X\rho X .
 \end{aligned}\qquad (39)
$$

During the reference channel sweep, depolarization is applied after the designated logical operation, followed by amplitude and phase channels on each touched wire. Readout flips are applied to the final computational-basis outcomes. Branch A treats each fixed local Euler block as one logical rotation group for its channel assignment. This is an explicitly specified logical simulator model, not a vendor-calibrated physical noise model.

For the noisy Branch B circuit, let $\mathcal F_{\mathbf Z}$ and $\mathcal I_{\boldsymbol\ell}$ denote the noisy forward preparation and noisy inverse circuit, and $\mathcal M$ the readout channel. The survival probability is

$$
 \begin{aligned}
 K_{\mathrm{surv}}(\mathbf Z,\boldsymbol\ell)
 &=\operatorname{Tr}[\Pi_0\,\mathcal M\circ\mathcal I_{\boldsymbol\ell}
 \circ\mathcal F_{\mathbf Z}(\Pi_0)],\\
 \Pi_0&=|0^{\otimes4}\rangle\langle0^{\otimes4}|.
 \end{aligned}\qquad (40)
$$

The equivalent adjoint-effect contraction is used for efficient reference simulation. The inverse circuit is noisy and therefore is not the inverse of the forward noisy channel. In zero noise, (40) reduces to (28). Given $M$ logical shots, the reference sampling estimator is $\widehat K_{\mathrm{surv}}=n_0/M$, $n_0\sim\operatorname{Binomial}(M,K_{\mathrm{surv}})$, while A uses joint bitstring sampling to preserve correlations between its four measured expectations. Phase 15 evaluates exact mixed-state probabilities and 8,192-shot simulated features with three shot replicates, including A-only, B-only and joint conditions. The noisy B vector is transformed using the **ideal frozen** whitening in (32).

These developmental quantum computations are NumPy/reference simulation with GPU graph training. Phase 16 independently reproduces the ideal A/B feature states using CUDA-Q's NVIDIA simulator, and executes the downstream measurement circuit and its explicit 2% terminal bit-flip channel using CUDA-Q sampling. Phase 16 does not apply the full moderate developmental channel suite to the CTQW.

## F. Quantum-output conformal prediction

### 1) Fit-only quantum measurement classifier

A distinct quantum measurement head is attached to the frozen fused representation $\mathbf h_{f,i}$. It neither refits the graph backbone nor resamples the old classifier probability using a classical Bernoulli draw. As shown in Fig. 5, the bounded experiment uses one chronological middle snapshot from each of the 61 original fold-0 fit storms, 14 separate calibration storms, 20 historical assessment storms and the separate Danas storm. For an even snapshot count, the upper middle is selected.

Let $\boldsymbol\mu_f,\boldsymbol\sigma_f$ be standardization quantities fitted on the selected fit embeddings, and let $\mathbf V_4$ contain the first four PCA loading vectors as rows, with PCA center $\boldsymbol\mu_{\mathrm{PCA}}$ and selected positive eigenvalues $\lambda_k^{\mathrm{PCA}}$. The four-angle encoding is

$$
 \begin{aligned}
 \mathbf z_f&=\mathbf V_4\left[(\mathbf h_f-\boldsymbol\mu_f)\oslash\boldsymbol\sigma_f-\boldsymbol\mu_{\mathrm{PCA}}\right],\\
 \varphi_k&=\frac\pi3\operatorname{clip}\!\left(
 \frac{z_{f,k}}{\max(\sqrt{\lambda_k^{\mathrm{PCA}}},10^{-8})},-3,3\right).
 \end{aligned}\qquad (41)
$$

The four-qubit head first applies $R_Y(\varphi_j)$ then $R_Z(\varphi_j/2)$ on each wire, followed by ordered ring CNOTs $j\rightarrow(j+1)\bmod4$. It then applies $R_Y(\varphi_j/2)$ and $R_Z(\varphi_j)$ on every wire, followed by CNOTs $1\rightarrow3$ and $0\rightarrow2$. If $C_{\mathrm{ring}}$ and $C_{\times}$ denote those ordered entanglers,

$$
 |\chi(\boldsymbol\varphi)\rangle =
 C_{\times}\left[\bigotimes_j R_Z(\varphi_j)R_Y(\varphi_j/2)\right]
 C_{\mathrm{ring}}\left[\bigotimes_j R_Z(\varphi_j/2)R_Y(\varphi_j)\right]|0^4\rangle.
 \qquad (42)
$$

The state densities for the two classes are averaged separately over their fit trajectories:

$$
 \overline\rho_c=\frac{1}{n_c}\sum_{a:y_a=c}|\chi_a\rangle\langle\chi_a|,
 \quad
 \mathbf D=\overline\rho_1-\overline\rho_0.
 \qquad (43)
$$

Equal weighting of the two class density matrices avoids domination by class prevalence in the readout objective. Let $\mathbf D=\sum_{j=1}^{16}\delta_j|d_j\rangle\langle d_j|$, with eigenvalues in ascending order. The implemented rank-eight projective readout is

$$
 \Pi_1=\sum_{j=9}^{16}|d_j\rangle\langle d_j|,\qquad
 \Pi_0=I_{16}-\Pi_1.
 \qquad (44)
$$

It maximizes $\operatorname{Tr}(\Pi_1\mathbf D)$ **under the fixed rank-eight projective constraint**: diagonalizing $\mathbf D$ and selecting the eight highest-eigenvalue eigenvectors achieves the maximum. It is not an unrestricted optimal binary measurement or a calibrated probability estimate. The registered measurement unitary $U_m$ places the top eigenvectors on odd little-endian basis indices and the remaining eigenvectors on even indices. Measuring qubit zero realizes $\Pi_1=U_m^\dagger(I_8\otimes|1\rangle\langle1|)U_m$ in the stated ordering. State-vector/observable parity is checked before scoring the assessment set.

![Fig. 5. Quantum-output conformal prediction. Graph embeddings and measurement basis are fitted solely on the original fit subset, calibration fixes a separate quantile for each shot/noise condition, and assessment prediction sets use the identical frozen head. The 20 historical storms and one separate Danas storm are descriptive assessment cases.](figures/fig05_qcp.png){width=6.4in}

### 2) Native measurement and finite-sample calibration

The Born probability of class $c$ and shot-based estimate are

$$
 p_c(\boldsymbol\varphi)=\langle\chi|\Pi_c|\chi\rangle,
 \qquad \widehat p_c(\boldsymbol\varphi)=\frac{N_c}{M},
 \qquad N_0+N_1=M. \qquad (45)
$$

For the terminal bit-flip case, measuring the same head with $p_r=0.02$ gives the analytical reference $p_1'=(1-2p_r)p_1+p_r$. The actual simulator samples the circuit including this channel; it does not draw software Bernoulli samples from $\widehat p_i$ of the original graph classifier. The native quantum readout is evaluated with 256 shots, 1,024 shots and 1,024 shots with the 2% terminal flip, alongside the exact ideal quantum head and the conventional frozen-graph CP reference.

Define the proposed binary count-based nonconformity score for a candidate label $c$ as

$$
 S(\boldsymbol\varphi,c)=1-\widehat p_c(\boldsymbol\varphi)
 =1-\frac{N_c}{M}. \qquad (46)
$$

The same score is applied to the calibration sample with its known proxy labels. In the pooled-bus rule, $m=14\times33=462$ scores are available. The storm-max alternative uses $m=14$ scores, each defined by the worst-covered bus in one selected calibration snapshot:

$$
 S_s^{\max}=\max_{i\in\mathcal V} S(\boldsymbol\varphi_{s,i},y_{s,i}). \qquad (47)
$$

For miscoverage level $\epsilon=0.10$, let $S_{(r)}$ be the $r$-th ordered calibration score of the chosen rule. The finite-sample quantile and test set are

$$
 \begin{aligned}
 r&=\lceil(m+1)(1-\epsilon)\rceil,\qquad
 q_\epsilon=\begin{cases}S_{(r)},&r\le m,\\1,&r>m,\end{cases}\\
 \Gamma_i&=\{c\in\{0,1\}: S(\boldsymbol\varphi_i,c)\le q_\epsilon\}.
 \end{aligned}\qquad (48)
$$

The quantile is separately computed for each seed, measurement condition and calibration rule. At the selected sample sizes the ranks are 417 for the pooled rule and 14 for the storm-max rule. Prediction sets are safe-only $\{0\}$, hazardous-only $\{1\}$, ambiguous $\{0,1\}$ or empty $\varnothing$. With correlated buses in the same event, pooled-bus empirical coverage should not be interpreted as a storm-level distribution-free guarantee. Under exchangeability of selected storm snapshots and a frozen fit/condition protocol, storm-max calibration targets simultaneous coverage across that selected snapshot's 33 labels; it does not cover all time positions of a future storm. The separate calibration/assessment shift and limited number of storms constrain the empirical conclusions.

The measured head is quantum; the count-to-score transformation, quantile ranking and set membership are conventional statistical operations. Thus the methodology implements a quantum-output conformal prediction variant rather than a quantum sorting algorithm.

## G. Continuous-time quantum walk for uncertainty-informed island candidates

### 1) From prediction sets to residual graphs

For the preselected 1,024-shot ideal QCP condition with pooled-bus calibration, three alternative screening scenarios are formed:

$$
 \begin{aligned}
 \mathcal F_{\mathrm{point}}&=\{i:\widehat p_{1,i}\ge0.5\},\\
 \mathcal F_{\mathrm{singleton}}&=\{i:\Gamma_i=\{1\}\},\\
 \mathcal F_{\mathrm{conservative}}&=\{i:1\in\Gamma_i\ \mathrm{or}\ \Gamma_i=\varnothing\}.
 \end{aligned}\qquad (49)
$$

These sets describe modeled potential contingencies, not observed outages. The use of an empty set as a conservative contingency flag is a stress-test policy, not a calibrated certainty of failure. For each flagged set $\mathcal F$, construct the residual branch set

$$
 \mathcal E_{\mathcal F}=\{\{i,j\}\in\mathcal E:i\notin\mathcal F,\ j\notin\mathcal F\}.
 \qquad (50)
$$

All 33 bus indices remain in the residual graph; flagged buses become isolated nodes. The normally-open documented ties and the learning self-loops are excluded. Fig. 6(a) depicts the structural Bus 6 scenario.

![Fig. 6. (a) Illustrative structural contingency removing the three active branches incident to Bus 6 (dashed red); the remaining radial sections and isolated failed bus are shown by color. (b) Six-qubit CTQW simulation, finite-shot transition probabilities and threshold-based partition discovery. A connected section is only a topological candidate; energized islanding and dispatch feasibility are not assessed.](figures/fig06_ctqw.png){width=6.4in}

### 2) Hamiltonian construction and quantum evolution

Six qubits provide $2^6=64$ computational basis states, sufficient to encode bus numbers 1 through 33 without remapping. States $0,34,\ldots,63$ are unused padding. The unweighted adjacency Hamiltonian is

$$
 H_{\mathcal F}=\sum_{\{i,j\}\in\mathcal E_{\mathcal F}}
 H_{ij},\qquad H_{ij}=|i\rangle\langle j|+|j\rangle\langle i|.
 \qquad (51)
$$

Every padding state has no incident Hamiltonian coupling. For a walk initialized at Bus $i$, $|\psi_i(0)\rangle=|i\rangle$, and in units where $\hbar=1$ the ideal transition is

$$
 |\psi_i(t_w)\rangle=e^{-\mathrm iH_{\mathcal F}t_w}|i\rangle,
 \qquad P_{ij}(t_w)=|\langle j|\psi_i(t_w)\rangle|^2.
 \qquad (52)
$$

The walk time $t_w=1$ is dimensionless and distinct from the weather forecast time. The quantum implementation uses a first-order Lie–Trotter product with $S=8$ steps and the fixed sorted edge order:

$$
 U_S(t_w)=\left[\mathop{\prod}_{\{i,j\}\in\mathcal E_{\mathcal F}}^{\longleftarrow}
 e^{-\mathrm i(t_w/S)H_{ij}}\right]^S
 \approx e^{-\mathrm iH_{\mathcal F}t_w}.
 \qquad (53)
$$

The arrow denotes application of gates in the implementation's chronological edge order. The approximation is necessary because edge-Hamiltonian terms sharing a bus need not commute. Exact simulated-state results in the experiment refer to the implemented Trotter circuit, not exact continuous evolution.

For each edge, a reversible basis permutation $W_{ij}$ maps its endpoints to two basis states differing only in the highest-index wire, with the remaining five wires equal to $11111$. This is implemented by the selected differing-bit swap, conditional XOR and bit flips. The edge propagator is realized as

$$
 e^{-\mathrm i\Delta_w H_{ij}}=
 W_{ij}^\dagger
 \left[C^5R_X(2\Delta_w)\right]W_{ij},
 \qquad \Delta_w=t_w/S.
 \qquad (54)
$$

In the selected two-dimensional subspace the propagator acts as $\cos\Delta_w I-\mathrm i\sin\Delta_w X$, and all other basis states remain unchanged. The circuit exhaustively initializes and samples each of the 33 bus states with $M_w=2048$ shots. The independent numerical reference is constructed from the matrix exponential of (51); it is not used in candidate partition construction.

### 3) Transition graph and island identification

For start Bus $i$, let $n_{ij}$ be the measured number of outcomes associated with Bus $j$. The finite-shot transition estimate and the inferred undirected reachability edge set are

$$
 \widehat P_{ij}=n_{ij}/M_w,\qquad
 \widehat{\mathcal E}_{\mathrm{walk}}=
 \{\{i,j\}:i<j,\ \max(\widehat P_{ij},\widehat P_{ji})>0.002\}.
 \qquad (55)
$$

The candidate partition is obtained by applying connected-component discovery to $\widehat{\mathcal G}_{\mathrm{walk}}=(\mathcal V,\widehat{\mathcal E}_{\mathrm{walk}})$ rather than directly using the physical adjacency. The reference partition is the connected components of $(\mathcal V,\mathcal E_{\mathcal F})$. With $\mathcal C$ denoting a partition, define $B_{ij}(\mathcal C)=1$ if buses $i,j$ belong to the same component and zero otherwise. Pair agreement is

$$
 \operatorname{Agreement}=1-
 \frac{\sum_{i<j}|B_{ij}(\widehat{\mathcal C})-B_{ij}(\mathcal C_{\mathrm{ref}})|}
 {\binom{N}{2}} .
 \qquad (56)
$$

Exact partition equality, pair agreement, padding-state leakage and maximum absolute transition-probability difference relative to the independent matrix exponential are reported. The component containing Bus 1 is tracked as the root component, even when that bus is itself flagged and isolated. The structural cases comprise the intact graph, isolated Bus 6, isolated Buses 6/18/25, and all buses isolated. For each seed, three historical storm snapshots are chosen by fixed hash-ID ordering and one Danas snapshot; each uses the three policies (49). Identical residual graphs are cached within each seed. This yields 16 scenario rows per seed, including structural cases, and 48 rows overall.

This step is a quantum-simulated topological partitioning strategy. No switching optimization, reactive or active power balance, source adequacy, voltage/thermal constraints, or island energization feasibility is solved. In particular, (55) is an empirical diffusion threshold, not a theorem that guarantees identification of all connected components at arbitrary evolution time or shot count.

## H. Integrated computation and reproducibility

Table II summarizes the role and mathematical input/output units of the four quantum components. The proposed method combines quantum expectation encoding, a genuinely pairwise fidelity kernel, quantum measurement-derived conformal scores and quantum adjacency evolution. Phase 15 model selection and its noise campaign are exploratory grouped development, and Phase 16 is a separately bounded downstream readout/walk experiment. The latter was executed using CUDA-Q 0.16 on the NVIDIA GPU simulation target on three RTX 2080 Ti devices with independently assigned seeds; the frozen PyTorch backbone is executed on CPU. Physical QPU execution and computational quantum speedup are not claimed.

**TABLE II. Implemented quantum components and representations.**

| Component | Qubits | Circuit input | Output and role |
|:---|---:|:---|:---|
| Branch A | 4 | One time-local angle vector | Four Z expectations per time; 16 history features |
| Branch B | 4 | Topology-conditioned four-step history | Fidelity to 16 fit-only landmarks; regularized features |
| Quantum CP | 4 | Fit-only PCA of frozen fused embedding | Binary class counts; conformal score and prediction set |
| CTQW | 6 | Residual adjacency and one initial bus | 2,048-shot transition row; island candidate partition |

The numerical effects of the branch/kernel ablations, controlled data availability, simulated-noise conditions, QCP coverage-efficiency tradeoff and CTQW component recovery are evaluated in the subsequent experimental results sections. The methodology is designed to assess conditional representational and downstream benefits with explicit classical controls rather than presume that the quantum components always outperform them.

---

**Draft traceability notes (for author review; replace with formal literature citations and reproducibility statement at paper assembly).** Equations (1)–(13) follow the frozen candidate-v3 implementation: [grid_geometry.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/grid_geometry.py), [phase2_data.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase2_data.py), [utils.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/utils.py), and [approved dataset](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/configs/approved_dataset.json). Equations (14)–(40) follow [phase15_graph.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase15_graph.py), [phase11b_graph.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase11b_graph.py), [phase5b_screen.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase5b_screen.py), [phase14_kernel.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase14_kernel.py), [phase12_kernel.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase12_kernel.py), [phase11d_kernel.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase11d_kernel.py), and [phase8a_noise.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase8a_noise.py). Equations (41)–(56) follow [phase16_analysis.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase16_analysis.py), [phase16_cudaq.py](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/src/phase16_cudaq.py), [phase16 runner](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/scripts/run_phase16.py) and [approved Phase 16 configuration](https://github.com/diem-john/Quantum-Triad/blob/1637f77dd450c3f910d3a3e7ea2dbcfd887ae729/configs/approved_phase16.json). Figures are original deterministic technical schematics generated from the same geometry and circuit specifications. Literature bibliography, novelty comparison, final IEEE Transactions template, and figures/table cross-reference renumbering remain subsequent preparation steps.
