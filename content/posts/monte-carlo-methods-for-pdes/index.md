---
title: "Walk on Anything: representations, composition, and models for physical fields"
date: 2026-10-12
lastmod: 2026-12-05
draft: false
completed: false
tags: [pdes, monte-carlo, domain-decomposition, representation-learning, physics-foundation-models]
description: "How Walk on Spheres supervises neural fields, operators, and planners, and what composing local PDE solutions across an interface would require."
summary: "A random walk can teach a network a temperature, a solution operator, or a field for planning. What would it have to teach us to join two rooms and conserve heat?"
showtoc: true
UseHugoToc: true
math: true
ShowReadingTime: true
---

Imagine measuring the temperature at one point in a building. A random walk starting there can tell us which wall supplied the heat. Now move the thermometer, change a wall temperature, or open a door between two rooms. Which part of the first calculation is still useful?

I followed this question through Hong Chul Nam’s work on neural Walk on Spheres. It leads from fitting a field at many points to learning an operator across many buildings. It also turns up in *Planning under Noise*, where the field tells a planner which way to move. The same sampling idea serves all three because a walk can supply a training target wherever we ask for one. What changes is the information the prediction must depend on.

For our work on LatentDDM, the hardest version is the open door. Two rooms that we could solve separately now exchange heat. I want to know what each room must communicate across the opening, and whether a learned sequence of local updates can bring the two predictions into balance.

## 1. How can one walk teach a field?

### A walk reveals boundary influence

For a harmonic Dirichlet problem on a bounded regular domain,

$$
\Delta u=0\quad\text{in }\Omega,\qquad u=g\quad\text{on }\partial\Omega,
$$

the solution at an interior point can be written

$$
u(x)=\mathbb E_x[g(B_\tau)].
$$

Here \(B_\tau\) is where Brownian motion starting at \(x\) first exits. Geometry determines the exit distribution; boundary values determine what we evaluate at the exit. **For this fixed operator and domain, changing \(g\) changes the answer without changing that distribution.**

Walk on Spheres exploits this representation by jumping between inscribed spheres instead of resolving every small Brownian step. Try the unit-disk example below: the boundary data are \(\cos(2\theta)\), and the exact interior field is \(x^2-y^2\). Its finite stopping tolerance and sampling uncertainty are separate sources of error. This is an original teaching example, not a reproduction of any paper's experiments.

{{< local-demo src="demos/walk-disk.html.txt" title="Interactive Walk on Spheres: change the query and number of walks" >}}

### From one thermometer to many buildings

In the disk above, try starting at the center. The exact temperature is zero, yet a single walk can return a value near either extreme of the boundary data. If we keep the query fixed and repeat the experiment, the average boundary payoff approaches zero by symmetry. A network offers another way to spend the walks: scatter the starting points throughout the disk and fit one function to their noisy returns.

Why should this work with even one return per query? Let \(a\) specify the PDE instance, \(x\) the query, and \(Y\) the random return. If its conditional mean is the solution \(u_a(x)\) and its variance is finite, the squared prediction error splits into two terms. For a prediction \(v\) fixed given \((a,x)\),

$$
\mathbb E[(v-Y)^2\mid a,x]
= (v-u_a(x))^2 + \operatorname{Var}(Y\mid a,x).
$$

Only the first term changes when we change the prediction. The best population prediction is therefore the same as if we had supplied the exact temperature. More walks can reduce training noise. A stopping rule that shifts the mean introduces a different error, which averaging alone will not remove.

Nam, Berner, and Anandkumar use recursive WoS estimates to train a coordinate network for Poisson problems. An interior source contributes along the walk in addition to the boundary payoff. Training shares information between query locations, and the loss can be evaluated without taking spatial derivatives of the predicted field. The authors also treat parameterized problems. [Neural Walk-on-Spheres, ICML 2024](https://proceedings.mlr.press/v235/nam24a.html)

Viswanath, Nam, and colleagues make the PDE instance itself an input to a neural operator. A training example now says which domain, boundary data, and coefficients produced the noisy value at the query. This lets the fitted model answer for a held-out instance in one forward pass. Their Poisson experiments include changing geometries and spatially varying coefficients. They also identify where the clean regression argument above stops applying exactly: their practical early termination and caching introduce bias. [WoS-NO, §§3–5](https://arxiv.org/html/2603.01193v2#S3)

### When the field has to guide a decision

Keep the floor plan, make one doorway the goal, and ask a robot to reach it under execution noise. A wall held at zero temperature drains heat from the room. The analogous absorbing wall drains the goal signal along a narrow corridor. An insulated wall lets that signal extend farther down the corridor. Walk on Stars (WoSt) handles the corresponding reflecting Neumann condition using local star-shaped regions. The goal still has a prescribed Dirichlet value. [Sawhney et al., Walk on Stars](https://research.nvidia.com/labs/prl/publication/sawhney2023wost/)

Chen, Nam, Deng, and Anandkumar use this distinction in *Planning under Noise*. Under their control–noise matching assumption, a transformation of the stochastic control value yields a desirability field governed by a screened Poisson equation. Weighted WoSt walks supervise the field, with a learned estimate of the remaining contribution when a walk reaches its step limit. At deployment, bounded local search uses the predicted field to choose a feasible move. The training walks and the route the robot executes have different jobs. [Planning under Noise, §§2 and 4](https://arxiv.org/html/2610.28623v2#S4)

[![Planning inputs, predicted desirability and extracted routes above a separate training branch showing walks and noisy field estimates.](figures/planning-under-noise.png)](figures/planning-under-noise.png)

*Follow the lower row during training and the upper row when planning a route. Several starting positions can query the same goal-conditioned field. Chen, Nam, Deng, and Anandkumar, [Fig. 2, p. 3](https://arxiv.org/pdf/2610.28623v2#page=3), cropped to the figure, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

Two neighboring values can each be close to their targets while their ordering is reversed. A planner following that slope would move the wrong way. This is why the paper supervises gradients as well as values and evaluates executed paths. Reflecting walls define the training field, while a collision during noisy execution can still end a trial. For heat conduction, the analogous downstream check will be the flux through the doorway. [Planning under Noise, §§4.3 and 6](https://arxiv.org/html/2610.28623v2#S6)

### What else can a walk teach?

There is another way to use a learned field. Li and colleagues run WoS at inference and query a neural field when a path reaches a chosen depth. The field estimates the unfinished part of the walk. This saves sampling work at the cost of any error in that continuation. Here the network participates in the estimator even after training. [Neural Caches for Monte Carlo Partial Differential Equation Solver, Fig. 2 and §6](https://www.cs.cornell.edu/~xideng/pub/li23ncache.pdf)

[Guiding-Based Importance Sampling for Walk on Stars](https://arxiv.org/abs/2410.18944v3) learns where to sample. A neural field predicts directional proposal distributions, with reflection at Neumann boundaries and a learned mixture with uniform sampling. The importance weights preserve the target integral when support and weighting are correct. The learned object is a proposal, not the solution field itself. A guide trained for one boundary-value problem can depend on those values; fixed geometry alone does not establish that the learned guide can be reused.

[![Huang and colleagues' method overview: a local walk feeds an online neural field and guiding distribution, followed by a comparison of solution and error images.](figures/guiding-overview.png)](figures/guiding-overview.png)

*Huang, Ling, Zhao, and Xu, [Fig. 1, v3, p.1](https://arxiv.org/pdf/2410.18944v3#page=1). Figure-only excerpt; copyright the authors. Follow the arrows: the network changes the sampling distribution. The displayed comparison is the authors' result, not a result from this blog.*

## 2. What should a room remember?

A temperature network gives us the answer under the boundary conditions we supplied. An operator can accept new conditions, provided we know what to supply. Opening the door leaves us with an unknown: the temperature along the interface is part of the global solution. Before deciding how to find it, consider what we could compute locally for *any* proposed interface temperature.

[Walk on Decomposed Subdomains (WoDS)](https://clementjambon.github.io/wods/) makes a different reusable object: local first-passage operators. It estimates short walks within subdomains and constructs overlapping co-edge regions to connect their interfaces. The paper's demonstrated setting is two-dimensional harmonic problems with homogeneous Neumann obstacles.

[![WoDS separates a domain into subdomains whose boundaries combine physical boundaries and artificial interfaces.](figures/wods-decomposition.png)](figures/wods-decomposition.png)

*Jambon, Nabizadeh, and Konaković Luković, [WoDS Fig. 5, p.5](https://clementjambon.github.io/wods/refs/wods.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop. The blue cuts create unknown interface values; they are not new prescribed physical boundary conditions.*

The useful representation is a map from boundary values to an interior response. After discretization, write this as \(u_i=H_i g_i\). One row of \(H_i\) records where an interior query exits; multiplying by boundary values gives its answer. This map describes a family of solutions rather than a single field.

[![WoDS first-passage walks and the row-wise exit-distribution and column-wise boundary-response interpretations of a local operator.](figures/wods-response.png)](figures/wods-response.png)

*Jambon, Nabizadeh, and Konaković Luković, [WoDS Fig. 8, p.8](https://clementjambon.github.io/wods/refs/wods.pdf#page=8), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop. Read the blue arrow as “where can this query exit?” and the magenta arrow as “how does this boundary input influence the interior?” These are two views of the same matrix entry.*

This gives the tokenization idea a physical meaning. A **field token** summarizes what a region is doing under one condition. A **response token** would summarize what the region can do under a specified family of conditions. The second may be more reusable, but it can require much more storage. Finding a compact, sufficiently accurate response representation is a research problem, not a benefit conferred by calling it a token.

### Local solutions need compatible interfaces

Having a response for each region does not tell us its unknown boundary inputs. Consider our own simple conduction example:

$$
-\frac{d}{dx}\left(k(x)\frac{du}{dx}\right)=0,
\qquad u(0)=0,\quad u(1)=1.
$$

The left half has conductivity 1; the right half has conductivity 4. Their resistances are \(R_L=1/2\) and \(R_R=1/8\). If the shared temperature is \(h\), matching the rightward heat flux requires

$$
\frac{0-h}{R_L}=\frac{h-1}{R_R}.
$$

Hence \(h=0.8\), and both fluxes equal \(-1.6\). Choosing \(h=0.5\) gives two locally valid linear fields that join continuously, but their fluxes are \(-1\) and \(-4\). Continuity alone has left a fictitious interface source or sink.

[![An analytic two-material conduction example compares a flux-compatible interface value of 0.8 with a continuous but incompatible value of 0.5.](figures/interface-response.png)](figures/interface-response.png)

*Original analytic example. The composition problem is to choose interface data that satisfy the physical coupling conditions. A visually smooth join is insufficient.*

Resistance is enough to describe this interval's endpoint response. To reconstruct an arbitrary interior conductivity profile, we also need the cumulative resistance \(r(x)=\int_a^x k(s)^{-1}ds\):

$$
u(x)=u(a)+[u(b)-u(a)]\frac{r(x)}{R_{[a,b]}}.
$$

So a representation must be sufficient for a declared operation: interface coupling, interior reconstruction, or both.

In WoDS, composition is a deterministic solve for interface values. With transient transition block \(Q\), absorbing block \(R\), and prescribed physical boundary values \(g\),

$$
(I-Q)h=Rg.
$$

Eventual absorption makes this discrete system well posed. Solving it avoids sampling global discrete walks; it does not remove error in the estimated local operators or their discretization. This is an interface-chain construction, not a claim that WoDS uses the flux-matching discretization in our toy example. [WoDS §5.](https://clementjambon.github.io/wods/refs/wods.pdf#page=9)

### Learning can choose the local conditions

Our [Learnable composition for neural operators](https://arxiv.org/abs/2609.03069v1) places learning in this selection step. LatentDDM evaluates a frozen local operator, summarizes the resulting local predictions, and predicts input corrections with a lightweight Transformer. It evaluates the same local operator a second time and assembles the fields.

[![The LatentDDM paper compares full-domain tokenization, two-pass learned composition, and iterative neural domain decomposition.](figures/latentddm-overview.png)](figures/latentddm-overview.png)

*Chen, Zhang, and Deng, [Fig. 1, p.4](https://arxiv.org/pdf/2609.03069v1#page=4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop. In the middle path, predictions become tokens, tokens select corrections, and corrected inputs produce new local fields. Those tokens therefore depend on the current problem instance.*

Two questions remain distinct: can the local operator produce the needed responses, and can the composition model select them? Better selection cannot repair a missing local response family. The paper's coverage/selection analysis formalizes this distinction under its assumptions (§3.2 and Appendix C). Its Darcy and airfoil experiments test this two-pass composer, not the sequential extension proposed in Section 3.

A related paper, [Learning to Solve PDEs on Neural Shape Representations](https://arxiv.org/abs/2512.21311v2), makes another choice. Local geometry-conditioned patches learn a normal-constant extension in a narrow Cartesian band; aggregation is followed by a conventional grid PDE update.

[![The neural-shape paper proceeds from surface samples through local coordinate patches and learned updates to aggregation and a grid PDE step.](figures/neural-shapes-pipeline.png)](figures/neural-shapes-pipeline.png)

*Welschinger, Liu, Wang, and Mitra, [Fig. 2, v2, p.4](https://arxiv.org/pdf/2512.21311v2#page=4). Figure-only excerpt, credited to the authors. Notice the intermediate local coordinate frames and the final grid solver: “mesh-free” does not mean representation-free or discretization-free. Open the figure to inspect its small labels.*

The narrow-band example makes a useful design test concrete. Its learned patch is useful because a grid update can consume the extension it produces. For our two rooms, the corresponding test is whether the composer can use a regional description to select compatible interface data. A compact encoding earns its place if that operation succeeds.

## 3. A next step for LatentDDM: model the solve as a sequence

The direction I want to explore is **sequential composition of physical fields**. LatentDDM already separates a local response model from the model that chooses its inputs. A possible next step is to let the composer build and refine a solution through a sequence of local decisions. KV caching would support that model's growing computational history.

This is a proposed research direction. The current LatentDDM paper does not demonstrate an autoregressive composition solver or its cache performance.

### What would the sequence contain?

A PDE field does not come with one obvious token order. We could generate spatial field blocks, advance physical time, or generate successive corrections to an approximate solution. Those choices define different learning problems.

For an initial elliptic study, I would explore **a sequence of local solve/update events**. Each event identifies a region, chooses its local conditions or correction, and records the resulting response. A region may appear more than once. The model predicts the next useful computation; it need not commit every region's final field on its first visit.

Let \(\mathcal P\) denote the full problem specification, including geometry, coefficients, forcing, and physical boundary conditions. Let \(\mathcal H_{m-1}\) be the history of completed update events. One candidate step is

$$
\begin{aligned}
(i_m,c_m)&=C_\phi(\mathcal P,\mathcal H_{m-1}),\\
v_m&=S_\theta(\mathcal P_{i_m},c_m),\\
\mathcal H_m&=\mathcal H_{m-1}\mathbin{\oplus}
(i_m,c_m,\operatorname{summary}(v_m)).
\end{aligned}
$$

Here \(i_m\) selects a region, \(c_m\) supplies its local conditions, and \(S_\theta\) is the local response model. The symbol \(\oplus\) means append a new event. The current full-domain approximation is assembled from the latest regional responses, with a specified rule for overlaps and interfaces. The event history and the current assembled field are different objects; the implementation must keep both consistent.

The index \(m\) counts **solver operations**, not physical time. An unsteady problem could have a physical-time sequence outside this composition loop, but those two axes should be evaluated separately.

This brings Julia Balla and Hannah Lawrence's [tokenization question](https://iclr-blogposts.github.io/2026/blog/2026/autoregressive-tokenization/) ([reading note](/reads/autoregressive-tokenization/)) directly into the next work: should a token describe a field block, an interface condition, a local response, or an update? And which ordering makes the next conditional prediction learnable? Domain composition supplies candidate units; it does not settle the representation or order.

### Why a causal history can have a KV cache

Suppose the composer encodes its event history with causal attention, conditioned on a fixed \(\mathcal P\). Earlier event representations cannot attend to later events. When a new event arrives, inference can retain the earlier keys and values and append only the new ones:

$$
\begin{aligned}
K_{1:m}&=[K_{1:m-1};k_m],\\
V_{1:m}&=[V_{1:m-1};v_m^{\mathrm{KV}}].
\end{aligned}
$$

The superscript distinguishes the attention value vector \(v_m^{\mathrm{KV}}\) from the local physical response \(v_m\). Every attention layer has its own cache. This is ordinary causal-prefix reuse applied to a proposed sequence of physical computations; the standard mechanism is explained in [Hugging Face's cache documentation](https://huggingface.co/docs/transformers/cache_explanation).

**A later event can correct a region without changing the earlier event's historical meaning.** The record “region 1 was updated at step 3” stays fixed even when region 1 is updated again at step 8. The model needs explicit region/step identities and a way to distinguish the latest state from earlier attempts. Merely concatenating old field values and treating them all as current would be incorrect.

[![Proposed sequential composer: full problem context and cached causal update history feed the next local decision, a local operator, and an updated field; each result appends a new event.](figures/sequential-composition.svg)](figures/sequential-composition.svg)

*Original next-work hypothesis. The field can be revised while the event history grows. Causal history K/V is reused within a solve; any separate static-response memory follows its own dependencies. This diagram describes an architecture to test, not a solver result.*

The cache is valid only if earlier token contents, conditioning, positions, masks affecting those tokens, and model weights remain unchanged. Rewriting an earlier event generally requires recomputing its affected suffix. Changing the PDE's boundary values starts a new problem and normally invalidates problem-conditioned history, even if geometry is unchanged. Caching should reproduce the same causal model evaluated without a cache; that equivalence does not establish physical accuracy or convergence.

### Elliptic coupling still requires a global view

A causal model of the *solve* does not make the *physics* spatially one-way. In the two-material example, the interface value depends on both endpoints and both resistances:

$$
h=\frac{R_R T_L+R_L T_R}{R_L+R_R}.
$$

Even an early left-region update needs a route to information about the right boundary. The complete problem can be encoded before the update sequence begins, and the composer can also use a coarse global solution or global residual information. The choice of what enters this context is part of the model design.

A one-pass raster scan may propagate errors or miss long-range compatibility. Repeated regional visits, coarse-to-fine sweeps, or learned region selection are candidate alternatives. They need convergence and cost tests. Attention alone does not guarantee conservation; the solve may need an interface correction, projection, or residual-based stopping rule. Computing that residual also costs work and must be included in timing.

The appeal of composition is that each sequential decision can invoke a substantial local computation. Instead of asking a sequence model to predict every scalar field value directly, we can ask it to choose useful conditions for a reusable local model. Whether this makes sequences shorter and conditionals easier is the hypothesis to test.

### Keep the kinds of memory distinct

The static-context idea remains useful, but it is a second neural memory beside the causal solve history. Numerical reuse is a third, with its own validity conditions:

| Memory | What it represents | When it can be reused |
|---|---|---|
| Causal history K/V | Earlier update events conditioned on this problem | As the same solve appends events without changing the prefix |
| Static-context K/V | Geometry, operator attributes, or response descriptors encoded independently of changing conditions | Across updates, and possibly across problems whose encoded context is identical |
| Numerical response maps / factors | A discretized physical operator | While the defining operator and discretization remain valid |

For example, changing endpoint temperatures from \((0,1)\) to \((1,0)\) changes \(h\) from 0.8 to 0.2. The resistances remain reusable; the old solve history is not automatically a valid prefix for the new problem. WoDS's fixed interface matrix similarly motivates response and factorization reuse when boundary values change.

[![WoDS shows three warehouse configurations in which local obstacle edits change global paths.](figures/wods-geometry-edits.png)](figures/wods-geometry-edits.png)

*Jambon, Nabizadeh, and Konaković Luković, [WoDS Fig. 3, p.3](https://clementjambon.github.io/wods/refs/wods.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure-only crop. Local edits can preserve some numerical operators while changing the global solution. Neural cache validity must be checked from the model's own dependencies.*

This also refines the connection to our existing work. Current LatentDDM tokens describe problem-dependent predictions and are composed jointly. They cannot simply be relabeled as a causal cache. A sequential successor could use those predictions as an initial state, learn an update-event representation, and introduce causal composition. It would need new training and rollout evaluation. For nonlinear problems, local responses may also depend on the changing state; a geometry cache does not remove that dependence.

## 4. What should the next work establish?

The ambition is to co-design **representation + sequential composition model + reusable inference infrastructure**. The first study should establish whether this combination solves a useful class of PDE problems accurately, and whether its sequential work is worth the cost.

A focused route from LatentDDM is:

1. **Choose the sequence with the representation.** On a controlled elliptic task, compare field-block tokens with interface/update tokens. Start with a fixed traversal; compare coarse-to-fine or residual-driven scheduling at matched compute. All variants must receive the same available problem information.
2. **Test composition on model-generated histories.** Begin with local-response pretraining, then train the composer on reference-solver trajectories or constructed correction sequences. Different valid update orders need not imply one uniquely correct trajectory. Evaluate free-running solves, repeated regional visits, error accumulation, and stopping behavior; teacher-forced next-step accuracy alone is insufficient.
3. **Isolate the value of sequential modeling.** On the Poisson subset, give a direct WoS-supervised operator and the regional composer the same training instances and walk budget. Test changed wall temperatures on familiar floor plans and held-out floor plans separately. Include current two-pass LatentDDM, iterative coupling, and a numerical interface solve with reusable factors. Match field accuracy and report interface flux mismatch, boundary error, residuals, local-operator calls, and end-to-end latency.
4. **Test the infrastructure separately.** Run the same causal model with and without prefix caching; check agreement, prefix edits, and changed problem conditioning. Ablate static-context reuse separately. Include numerical baselines that reuse response maps or factorizations.

Caching avoids re-encoding a growing prefix, but it does not eliminate attention over that prefix or the sequential critical path. With \(T\) update events, \(N\) static context tokens, width \(d\), and \(L\) layers, a dense cached design uses order \(L(T+N)d\) KV storage. Its attention interactions over the full rollout still cost order \(L(T^2+TN)d\), assuming each event attends to its history and static context. These counts exclude the local PDE models, feed-forward layers, context preparation, and physical checks.

We should therefore measure time to a specified solution error, including preparation and correction. Parallel regional batches, hierarchical summaries, or selective history retrieval may improve scaling, but each changes the dependency structure or model and requires an accuracy check. Reuse across many problems is a separate opportunity from prefix reuse within one solve.

I would start with the two-room test. Reverse the endpoint temperatures, predict the new interface temperature, and measure the heat flux independently on each side. Then move the interface and repeat. A model that answers the first query cheaply has learned something about changing loads. A model that also restores flux balance after the second change gives us a reason to study how it composes regions. Only then would I ask how much of its update history is worth caching.

## Sources and reading scope

This is a targeted comparison of methods and representations, with original analytic reasoning. It is not an independent benchmark reproduction. Source figures retain their authorship; captions explain the particular feature used in the argument. Click a figure to inspect it at full resolution. Entries follow their order in the text.

- Nam, Berner, and Anandkumar, [Solving Poisson Equations using Neural Walk-on-Spheres](https://proceedings.mlr.press/v235/nam24a.html), ICML 2024.
- Viswanath, Nam, Deng, Berner, Anandkumar, and Bera, [Operator Learning Using Weak Supervision from Walk-on-Spheres, v2](https://arxiv.org/abs/2603.01193v2), §§3–5.
- Sawhney, Seyb, Jarosz, and Crane, [Walk on Stars: A Grid-Free Monte Carlo Method for PDEs with Neumann Boundary Conditions](https://research.nvidia.com/labs/prl/publication/sawhney2023wost/).
- Chen, Nam, Deng, and Anandkumar, [Planning under Noise with Neural Operators, v2](https://arxiv.org/abs/2610.28623v2), §§2, 4, 6 and Fig. 2.
- Li, Yang, Deng, De Sa, Hariharan, and Marschner, [Neural Caches for Monte Carlo Partial Differential Equation Solver](https://doi.org/10.1145/3610548.3618141), Fig. 2 and §§4, 6.
- Huang et al., [Guiding-Based Importance Sampling for Walk on Stars, v3](https://arxiv.org/abs/2410.18944v3), especially §4 and Fig. 1.
- Jambon, Nabizadeh, and Konaković Luković, [Walk on Decomposed Subdomains](https://clementjambon.github.io/wods/refs/wods.pdf), especially §§3–5 and Figs. 3, 5, 8.
- Chen, Zhang, and Deng, [Learnable composition for neural operators, v1](https://arxiv.org/abs/2609.03069v1), §3, Fig. 1, and Appendix C.
- Welschinger et al., [Learning to Solve PDEs on Neural Shape Representations, v2](https://arxiv.org/abs/2512.21311v2), §3 and Fig. 2.
- Balla and Lawrence, [Square Peg, Round Hole](https://iclr-blogposts.github.io/2026/blog/2026/autoregressive-tokenization/), ICLR Blogposts 2026.
