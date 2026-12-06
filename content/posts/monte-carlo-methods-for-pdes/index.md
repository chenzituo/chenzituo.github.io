---
title: "Walk on Anything: what a random walk teaches about learning and composing physical fields"
date: 2026-10-12
draft: false
completed: false
tags: [pdes, monte-carlo, domain-decomposition, representation-learning, physics-foundation-models]
description: "One property of random walks, that they forget how they arrived, explains how walks supervise neural fields, what a subdomain must remember, and why joining subdomains is a sequence of local solves."
summary: "A random walk forgets how it reached a doorway. That one property lets walks train neural fields, tells each room of a building what to remember, and turns joining rooms into a sequence of local solves that we might learn."
showtoc: true
UseHugoToc: true
math: true
ShowReadingTime: true
---

Imagine a building whose outer walls are held at known temperatures, and a thermometer somewhere inside. There is a surprisingly direct way to predict its reading: release a random walker at the thermometer, let it wander until it touches a wall, and note that wall's temperature. The average over many walkers is the steady-state temperature at the thermometer.

This post follows one property of that walker: **it forgets how it got where it is.** Once a walker reaches a doorway, what happens next depends only on the doorway, not on the route that led there. I find this property worth a whole post because it answers three questions that neural PDE work usually treats separately:

1. **Supervision.** Why can a single noisy walk train a neural network? (Section 1)
2. **Representation.** What must one room remember so that it can be reused in another building? (Section 2)
3. **Composition.** When we open a door between two rooms we have already solved, how should we join them? (Section 3)

The third answer leads to the direction I most want to pursue next, as a successor to our LatentDDM composition model: treat solving a large domain as a **sequence of local solves**, and learn which local solve to do next (Section 4). Section 5 says what experiment would convince me it works.

## 1. One noisy walk is enough to train a field

### The walk

Steady heat conduction with fixed wall temperatures is Laplace's equation:

$$
\Delta u=0\quad\text{in }\Omega,\qquad u=g\quad\text{on }\partial\Omega.
$$

Its solution has a probabilistic formula (Kakutani's theorem):

$$
u(x)=\mathbb E_x[g(B_\tau)],
$$

where \(B_\tau\) is the point at which a Brownian motion started at \(x\) first touches the boundary. Read it in two parts. **The geometry decides where walkers end up; the wall temperatures decide what they report.** Change \(g\) and the same exit distribution gives a new answer.

Walk on Spheres (WoS) makes this practical. Instead of simulating tiny Brownian steps, it jumps to a random point on the largest circle that fits inside the domain, and repeats until it is within a small distance of the boundary. In the demo below the domain is a unit disk with boundary temperature \(\cos(2\theta)\), so the exact answer is \(x^2-y^2\). Move the query and change the number of walks to see the estimate and its uncertainty. This is an original teaching example.

{{< local-demo src="demos/walk-disk.html.txt" title="Interactive Walk on Spheres: change the query and number of walks" >}}

### Why one walk per point is enough

Start a walk at the center of the disk. The exact temperature is zero, but a single walk returns a value anywhere between \(-1\) and \(1\). That looks useless, until we stop repeating walks at one point and instead scatter single walks over the whole disk, then fit one smooth function to all of their noisy returns.

Here is why that works. Let \(a\) describe the problem (geometry, wall temperatures, sources), \(x\) the query point, and \(Y\) the value one walk returns. If the walk is unbiased, \(\mathbb E[Y\mid a,x]=u_a(x)\). For any prediction \(v\),

$$
\mathbb E[(v-Y)^2\mid a,x]
= \underbrace{(v-u_a(x))^2}_{\text{depends on }v}
+ \underbrace{\operatorname{Var}(Y\mid a,x)}_{\text{does not}}.
$$

Walk noise adds a constant to the loss; it does not move the minimizer. A network trained with squared error on one-walk labels is therefore aiming at the true temperature, exactly as if we had given it clean labels. More walks only make training less noisy. The one thing averaging cannot fix is **bias**: if we stop walks early in a way that shifts their mean, the network learns the shifted answer.

### What the network is asked to depend on

This single fact has been used in several ways. In every row below, the walk supplies the same thing, an unbiased value at any point we choose. What changes is what the network must depend on.

| Work | What the network learns | Depends on |
|---|---|---|
| [Neural Walk-on-Spheres](https://proceedings.mlr.press/v235/nam24a.html) (Nam, Berner, Anandkumar) | The solution field of a Poisson problem | The query point (and problem parameters) |
| [WoS-NO](https://arxiv.org/html/2603.01193v2#S3) (Viswanath, Nam, et al.) | A neural operator across problems | The query point and the whole problem instance |
| [Planning under Noise](https://arxiv.org/html/2610.28623v2#S4) (Chen, Nam, Deng, Anandkumar) | A goal-conditioned field that a robot follows | The query point and the goal |
| [Neural Caches](https://www.cs.cornell.edu/~xideng/pub/li23ncache.pdf) (Li et al.) | The expected remainder of a walk, queried at inference | The point where the walk is cut off |

Two of these deserve a closer look.

**WoS-NO** moves from fitting one building to learning a map from buildings to temperatures. A training example now says which domain, boundary data, and coefficients produced the noisy value, so the trained model can answer for a new building in one forward pass. The authors are explicit about where the clean argument above stops holding: their practical early termination and caching introduce bias (§§3–5).

**Planning under Noise** asks for more than values. A robot must reach a goal doorway despite noisy motion. Under the paper's control–noise matching assumption, a transformed value function satisfies a screened Poisson equation. The goal is held at a fixed value, like a heated wall, while obstacles act as insulated, reflecting walls; the walks handle those using [Walk on Stars](https://research.nvidia.com/labs/prl/publication/sawhney2023wost/). Weighted walks supervise the field, and a robot then climbs it.

[![Planning inputs, predicted desirability and extracted routes above a separate training branch showing walks and noisy field estimates.](figures/planning-under-noise.png)](figures/planning-under-noise.png)

*Lower row: walks generate noisy training values. Upper row: the trained field guides routes from several starting points to one goal. Chen, Nam, Deng, and Anandkumar, [Fig. 2, p. 3](https://arxiv.org/pdf/2610.28623v2#page=3), cropped to the figure, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The planner exposes a point that is easy to miss. Two neighboring values can each be accurate while their *order* is reversed, and a robot following that slope walks the wrong way. That is why the paper also supervises gradients and judges success by the executed paths (§§4.3, 6). **The test of a learned field is the operation that consumes it.** For heat conduction, the analogous test is the heat flux through a doorway, and it returns in Section 3.

All of these methods still treat the building as one domain. The forgetting property says more.

## 2. What should a room remember?

### The walk splits at a room's boundary

Pick one room \(\Omega_i\) inside the building. A walker starting at \(x\) in that room must leave it at some point. Because the walker forgets its past, the temperature at \(x\) is the average of the temperatures where it leaves the room:

$$
u(x)=\mathbb E_x\big[u(B_{\tau_i})\big],\qquad \tau_i=\text{first exit time from }\Omega_i .
$$

Each exit point is either on a physical wall, where the temperature is known, or in a doorway, where it is not. So **everything a room contributes to the global solution is its exit distribution**: for each point inside, where do walkers leave? Two rooms with the same shape have the same exit distribution, whatever the rest of the building looks like.

[Walk on Decomposed Subdomains (WoDS)](https://clementjambon.github.io/wods/) builds a solver on exactly this idea for two-dimensional harmonic problems with insulated obstacles. It splits the domain into subdomains and estimates short walks inside each one.

[![WoDS separates a domain into subdomains whose boundaries combine physical boundaries and artificial interfaces.](figures/wods-decomposition.png)](figures/wods-decomposition.png)

*The blue cuts are doorways we introduced: their temperatures are unknowns, not new boundary conditions. Jambon, Nabizadeh, and Konaković Luković, [WoDS Fig. 5, p.5](https://clementjambon.github.io/wods/refs/wods.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop.*

### The room's response

After discretizing the room's boundary, its exit distribution becomes a matrix \(H_i\) that maps boundary temperatures \(g_i\) to interior temperatures:

$$
u_i=H_i\,g_i .
$$

There are two ways to read this matrix. A **row** answers "where can a walker starting at this interior point exit?" A **column** answers "how much does this boundary point warm the interior?"

[![WoDS first-passage walks and the row-wise exit-distribution and column-wise boundary-response interpretations of a local operator.](figures/wods-response.png)](figures/wods-response.png)

*Blue arrow: where can this query exit? Magenta arrow: how does this boundary input influence the interior? They are two views of the same matrix. Jambon, Nabizadeh, and Konaković Luković, [WoDS Fig. 8, p.8](https://clementjambon.github.io/wods/refs/wods.pdf#page=8), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop.*

This gives a precise meaning to a question that comes up whenever we tokenize physical fields. A **field token** summarizes what a room is doing under one set of boundary conditions. A **response token** would summarize what the room *can* do under any boundary conditions, which is what reuse across buildings requires. The response is more reusable but potentially much larger. Compressing it without losing what composition needs is, to me, one of the central open problems in this area.

### How much a response must contain depends on its use

A one-dimensional example shows that "what to remember" depends on the question. For steady conduction through a bar with conductivity \(k(x)\), the response at the two ends is a single number: the resistance \(R=\int k(s)^{-1}ds\). That is enough to couple the bar to its neighbors. Reconstructing the temperature *inside* the bar needs more, namely the cumulative resistance \(r(x)=\int_a^x k(s)^{-1}ds\):

$$
u(x)=u(a)+[u(b)-u(a)]\,\frac{r(x)}{R}.
$$

[Learning to Solve PDEs on Neural Shape Representations](https://arxiv.org/abs/2512.21311v2) makes the same point in a different setting. Its learned local patches produce an extension of surface data into a thin band, because that is what the following grid PDE update consumes.

[![The neural-shape paper proceeds from surface samples through local coordinate patches and learned updates to aggregation and a grid PDE step.](figures/neural-shapes-pipeline.png)](figures/neural-shapes-pipeline.png)

*The learned part produces exactly what the final grid solver needs. Welschinger, Liu, Wang, and Mitra, [Fig. 2, v2, p.4](https://arxiv.org/pdf/2512.21311v2#page=4). Figure-only excerpt, credited to the authors. Open the figure to read its small labels.*

## 3. Joining rooms is a sequence of local solves

### Walkers crossing doorways

Now open the doors. Each doorway temperature is unknown, but the splitting rule from Section 2 applies there too: a walker starting in a doorway wanders through the rooms around it and either reaches a wall or reaches another doorway. (WoDS builds small overlapping regions around each doorway for this step.) Collect the doorway temperatures in a vector \(h\). Let \(Q\) hold the probabilities of going from one doorway point to another, and \(R\) the probabilities of reaching a wall. Then

$$
h=Qh+Rg
\qquad\Longleftrightarrow\qquad
(I-Q)\,h=R\,g .
$$

This is the interface system WoDS solves ([§5](https://clementjambon.github.io/wods/refs/wods.pdf#page=9)). Every walker is eventually absorbed by a wall, which makes the system well posed. Solving it deterministically avoids simulating long global walks. It does not remove the sampling error in the estimated local operators.

Expanding the inverse makes the walk picture visible:

$$
h=Rg+QRg+Q^2Rg+\cdots
$$

The \(k\)-th term collects walkers that hop between doorways \(k\) times before reaching a wall. Computing these partial sums one room at a time means updating a room's doorway values from its neighbors' current values, then moving on. That is a discrete form of the classical **Schwarz alternating method** for domain decomposition. **Composing rooms with walks and composing them with repeated local solves are the same calculation, organized differently.**

### Two lessons from this picture

**Order matters.** We can update every doorway at once from the previous values (a Jacobi sweep), or one room at a time, each using its neighbors' newest values (a Gauss–Seidel sweep). For nonnegative systems like this one, the classical Stein–Rosenberg comparison says that when the simultaneous sweep converges, the sequential one converges at least as fast. The order of local updates is therefore a computational choice with measurable consequences, not a formatting detail.

**Long buildings are slow.** In a room deep inside the building with few physical walls, walkers rarely get absorbed and keep hopping between doorways. The series then converges slowly, and information crosses only about one room per sweep. Numerical domain decomposition fixes this with a coarse, building-wide correction (two-level Schwarz methods). Insulated walls make it worse, because reflecting walkers survive longer.

### The walk gets compatibility for free; a learned composer must earn it

Exact walks always produce physically consistent doorway temperatures. A model that *predicts* them does not. Here is the simplest case, our own example:

$$
-\frac{d}{dx}\left(k(x)\frac{du}{dx}\right)=0,
\qquad u(0)=0,\quad u(1)=1.
$$

The left half has conductivity 1 and the right half conductivity 4, so the resistances are \(R_L=1/2\) and \(R_R=1/8\). If the shared temperature is \(h\), the heat flowing out of the left half must equal the heat flowing into the right half:

$$
\frac{0-h}{R_L}=\frac{h-1}{R_R}
\quad\Longrightarrow\quad h=0.8 .
$$

Now suppose a composer predicts \(h=0.5\). Each half is still a valid local solution, and the two join continuously, but the fluxes are \(-1\) and \(-4\). The joint has become a fictitious heat sink.

[![An analytic two-material conduction example compares a flux-compatible interface value of 0.8 with a continuous but incompatible value of 0.5.](figures/interface-response.png)](figures/interface-response.png)

*Original analytic example. A visually smooth join can still violate conservation; the test is the flux on both sides.*

This is why I would always report flux mismatch at the interfaces when evaluating a learned composer, not only field error.

### LatentDDM: a learned shortcut through the sweeps

Our paper, [Learnable composition for neural operators](https://arxiv.org/abs/2609.03069v1), can be read in this light. Instead of many Schwarz sweeps, LatentDDM evaluates a frozen local operator on each region, summarizes the local predictions, and uses a lightweight Transformer to predict corrected local inputs. It then evaluates the local operator once more and assembles the field: two passes in total.

[![The LatentDDM paper compares full-domain tokenization, two-pass learned composition, and iterative neural domain decomposition.](figures/latentddm-overview.png)](figures/latentddm-overview.png)

*Middle path: predictions become tokens, tokens select corrections, and corrected inputs produce new local fields. Chen, Zhang, and Deng, [Fig. 1, p.4](https://arxiv.org/pdf/2609.03069v1#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop.*

Two different things must go right. The local operator must be able to produce the response that is needed (coverage), and the composer must find the inputs that produce it (selection). A better composer cannot repair a missing response. The paper formalizes this split under its assumptions (§3.2 and Appendix C) and tests the two-pass composer on Darcy and airfoil problems.

## 4. Proposal: learn the sweep

Section 3 suggests a question that I think is the right next step after LatentDDM: **can a sequence model learn a better sweep than Schwarz?** It would choose which room to update and what correction to apply, so that it reaches a given accuracy with fewer local solves. Two passes are a fixed budget; a sequence lets the model spend more steps on hard problems and fewer on easy ones. Everything in this section is a proposal; none of it has been built or tested yet.

### One step of the sequence

Let \(\mathcal P\) be the full problem (geometry, coefficients, sources, wall temperatures) and \(\mathcal H_{m-1}\) the history of local updates so far. One step is

$$
\begin{aligned}
(i_m,c_m)&=C_\phi(\mathcal P,\mathcal H_{m-1}),\\
v_m&=S_\theta(\mathcal P_{i_m},c_m),\\
\mathcal H_m&=\mathcal H_{m-1}\oplus\big(i_m,c_m,\operatorname{summary}(v_m)\big).
\end{aligned}
$$

In words: the composer \(C_\phi\) picks a region \(i_m\) and its boundary conditions \(c_m\), the local solver \(S_\theta\) computes that region's response \(v_m\), and the event is appended (\(\oplus\)) to the history. The current field is assembled from each region's latest response. A region can be visited more than once, just as a Schwarz sweep revisits rooms. The index \(m\) counts solver steps, not physical time.

[![Proposed sequential composer: full problem context and cached causal update history feed the next local decision, a local operator, and an updated field; each result appends a new event.](figures/sequential-composition.svg)](figures/sequential-composition.svg)

*Original diagram of the proposed loop. The field is revised while the event history only grows. This is an architecture to test, not a solver result.*

Section 3 tells us what this model must be able to do:

- **See the whole building.** In the two-material example the doorway temperature depends on both ends, \(h=(R_RT_L+R_LT_R)/(R_L+R_R)\). Even the first local update needs information about the far wall, so \(\mathcal P\) is encoded before the sequence starts. In effect, the model must play the role of the coarse correction that keeps long buildings from converging slowly.
- **Choose a good order.** The Stein–Rosenberg comparison says order already matters for a fixed sweep. Julia Balla and Hannah Lawrence ask the matching question for generative models: which [ordering of tokens](https://iclr-blogposts.github.io/2026/blog/2026/autoregressive-tokenization/) ([my reading note](/reads/autoregressive-tokenization/)) makes the next prediction easiest to learn? Here the two questions meet, and the solver side gives a baseline to beat.
- **Conserve heat.** Attention does not enforce flux balance. The loop may need an interface correction or a residual-based stopping rule, and its cost counts.

### Why a KV cache fits naturally

If the composer reads its history with causal attention, earlier events never attend to later ones. When a new event arrives, the keys and values of earlier events can be kept and only the new ones computed:

$$
K_{1:m}=[K_{1:m-1};k_m],\qquad V_{1:m}=[V_{1:m-1};v_m^{\mathrm{KV}}].
$$

(The superscript separates the attention value \(v_m^{\mathrm{KV}}\) from the physical response \(v_m\).) This is the standard [causal-prefix cache](https://huggingface.co/docs/transformers/cache_explanation) applied to a history of physical computations. Revisiting region 1 at step 8 does not change the record that region 1 was updated at step 3, so the record stays valid. The model only needs to know which event is the latest for each region.

The cache is valid as long as earlier events, the problem encoding, and the model weights are unchanged. A new set of wall temperatures is a new problem with a new history. What *can* be reused across problems is different, and it is worth keeping the three kinds of memory apart:

| Memory | What it stores | Reusable when |
|---|---|---|
| Causal history K/V | Earlier update events within one solve | The same solve appends new events |
| Static-context K/V | Geometry and operator attributes, encoded independently of boundary data | Updates and problems share that encoded context |
| Numerical response maps | A room's discretized response \(H_i\) or factorization | The room's operator and discretization are unchanged |

Swapping the end temperatures from \((0,1)\) to \((1,0)\) moves the doorway temperature from 0.8 to 0.2. The resistances (a response) are still valid; the old solve history is not.

A cache saves re-encoding, not attention. With \(T\) events, \(N\) static context tokens, width \(d\), and \(L\) layers, the cache holds order \(L(T+N)d\) numbers, and attention over a full rollout still costs order \(L(T^2+TN)d\), before counting local solves. The honest cost metric is time to a given accuracy, including everything.

## 5. What would convince me

A learned sweep has to beat a strong classical one on equal terms. The experiment I would run:

1. **Baseline.** Multiplicative Schwarz, with and without a coarse correction, using the *same* local solver. Count local solves to reach a fixed error, and report flux mismatch, residual, and wall-clock time including model overhead. Include current two-pass LatentDDM.
2. **Order.** Compare a fixed raster order, a residual-driven order, and a learned order at matched compute.
3. **Free-running solves.** Evaluate the composer on its own histories, including revisits and stopping, not only teacher-forced next-step accuracy.
4. **Generalization.** Test new wall temperatures on familiar floor plans separately from new floor plans. On the Poisson subset, compare with a WoS-supervised operator trained on the same instances and walk budget.
5. **Cache.** Confirm identical outputs with and without caching before timing anything.

I would start with the two rooms. Swap the end temperatures, predict the new doorway temperature, and measure the heat flux on each side independently. Then move the doorway and repeat. A model that answers the first question cheaply has learned something about changing loads. A model that also restores flux balance after the second change has learned something about composition, and that is the model worth scaling to a building.

## Sources and reading scope

This is a targeted comparison of methods, with original analytic reasoning; it does not reproduce any benchmark. Source figures retain their authorship, and captions explain the feature used in the argument. Click a figure to see it at full resolution. Entries follow their order in the text.

- Nam, Berner, and Anandkumar, [Solving Poisson Equations using Neural Walk-on-Spheres](https://proceedings.mlr.press/v235/nam24a.html), ICML 2024.
- Viswanath, Nam, Deng, Berner, Anandkumar, and Bera, [Operator Learning Using Weak Supervision from Walk-on-Spheres, v2](https://arxiv.org/abs/2603.01193v2), §§3–5.
- Chen, Nam, Deng, and Anandkumar, [Planning under Noise with Neural Operators, v2](https://arxiv.org/abs/2610.28623v2), §§2, 4, 6 and Fig. 2.
- Li, Yang, Deng, De Sa, Hariharan, and Marschner, [Neural Caches for Monte Carlo Partial Differential Equation Solver](https://doi.org/10.1145/3610548.3618141), Fig. 2 and §§4, 6.
- Sawhney, Seyb, Jarosz, and Crane, [Walk on Stars: A Grid-Free Monte Carlo Method for PDEs with Neumann Boundary Conditions](https://research.nvidia.com/labs/prl/publication/sawhney2023wost/).
- Jambon, Nabizadeh, and Konaković Luković, [Walk on Decomposed Subdomains](https://clementjambon.github.io/wods/refs/wods.pdf), especially §§3–5 and Figs. 5, 8.
- Welschinger et al., [Learning to Solve PDEs on Neural Shape Representations, v2](https://arxiv.org/abs/2512.21311v2), §3 and Fig. 2.
- Chen, Zhang, and Deng, [Learnable composition for neural operators, v1](https://arxiv.org/abs/2609.03069v1), §3, Fig. 1, and Appendix C.
- Balla and Lawrence, [Square Peg, Round Hole](https://iclr-blogposts.github.io/2026/blog/2026/autoregressive-tokenization/), ICLR Blogposts 2026.
- Background: Kakutani's probabilistic solution of the Dirichlet problem; the Schwarz alternating method and two-level domain decomposition; the Stein–Rosenberg theorem for Jacobi and Gauss–Seidel iterations.
