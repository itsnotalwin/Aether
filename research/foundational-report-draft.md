# Foundational research report — draft text extraction

Source: user-supplied 38-page DOCX, 4 December 2026. This is an unedited text extraction, not the original Word file; equations and table formatting may be missing or damaged. See review.md for known citation errors. Claims are not independently validated.

<PARSED TEXT FOR PAGE: 1 / 38>

AETHER — Foundational Deep Research Report
Research cut-off: 4 December 2026, Africa/Johannesburg
Repository: itsnotalwin/Aether, inspected read-only. The repository was empty at
the time of research, and no modifications were made. [1]
Authoritative mission: the complete uploaded 21-section AETHER research
brief. fileciteturn0file0
Complete downloadable Markdown: AETHER Foundational Deep Research —
2026-12-04

Executive judgement and fundamental research questions
AETHER is a credible research programme, but the evidence does not support
beginning with its most literal interpretation: a neural network whose fine-
grained inner-loop computation jumps continuously between arbitrary Internet
hosts. Existing distributed inference systems show that this is technically
possible, but Internet latency, churn, privacy boundaries and activation-transfer
costs strongly penalise sequential remote execution. Petals, for example,
distributes transformer blocks across Internet-connected machines and explicitly
handles unavailable hosts; LLMlet demonstrates distributed browser inference
using WebRTC, yet its own documented limitations include sequential inter-peer
execution, communication overhead, lack of parallelism and dependence on
external signalling. [2]

The stronger AETHER hypothesis is therefore:

    Can a compact, elastic, recurrent network of interchangeable neural
    modules communicate through a narrow packet-like latent
    interface, allocate computation dynamically, tolerate missing
    modules and execute locally by default while allowing physical
    placement, caching and occasional remote execution to change
    without changing the learned logical architecture?

That formulation preserves what is genuinely interesting about the idea without
assuming that WAN communication is itself computationally advantageous.

The strongest initial research direction is elastic packet-recurrent modular
computation: small recurrent modules, sparse conditional activation, explicit
computation budgets, topology dropout and a stable latent interface.
Compression, adaptive precision, browser execution and P2P networking should

<PARSED TEXT FOR PAGE: 2 / 38>

then be introduced independently. This sequencing is important because
otherwise a failure could be caused by routing, recurrence, ternary training,
quantised communication, browser kernels or networking with no way to
identify which mechanism failed.

AETHER should be judged against difficult falsification criteria rather than
novelty-by-combination. The project should be narrowed or abandoned if a
weight-tied GRU/transformer achieves the same task performance with lower
memory and complexity; if learned routing collapses into a fixed chain; if module
replacement requires global retraining; if resilience merely comes from wasteful
duplication; or if communication consistently costs more than the computation it
saves. Conversely, a compelling result would be a reproducible Pareto
improvement under matched budgets: higher held-out generalisation, lower
deployed bytes, lower active FLOPs, lower energy, superior fault tolerance, or
some combination thereof.

The central questions are therefore whether recurrent depth can substitute for
stored parameters; whether sparse modular specialisation survives module
removal; whether a narrow latent “thin waist” can remain stable across
independently evolving modules; whether low-bit weights and messages improve
actual byte/joule/latency economics rather than only nominal model size;
whether dynamic stopping avoids wasted recurrence; whether local or delayed
learning rules can substantially reduce global synchronisation; and whether any
realistic network regime makes remote module execution preferable to
downloading and caching a module locally.

A second conclusion is equally important: small parameter count must not be
confused with cheap intelligence. A recursively reused 7M-parameter model
can still require enormous numbers of training iterations or substantial test-time
computation. Likewise, a 1.76-bit weight format can have far larger live inference
memory and dramatically larger training memory. AETHER should track five
costs separately throughout its life: stored parameters, activated computation,
transient memory, training optimisation state and communication.

State of the art, compression, alternative architectures and
prior art
Extreme compression. PrismML’s Ternary Bonsai 2.5 27B is genuine and was
announced on 24 November 2026. PrismML describes it as based on Qwen3.8 27B
with a nominal 5.9 GB model footprint and Apache-2.0 weights. The official
demo repository exposes Q2_0, PQ2_0 and PTQ1_0 formats, reports PTQ1_0 at

<PARSED TEXT FOR PAGE: 3 / 38>

approximately 1.76 bits per weight, and supports llama.cpp-based execution on
NVIDIA/Intel systems plus MLX on Apple hardware. PrismML states that the 27B
model retains much of the full-precision base model’s agentic performance. For
example, its published table reports SWE-bench Verified scores of 80.6 for
Qwen3.8 27B, 60.8 for Bonsai 2 and 75.6 for Bonsai 2.5; other reported
benchmarks include Terminal-Bench, AppWorld, τ³-Bench, BigCodeBench and
LiveCodeBench. These benchmark and throughput figures are author-reported,
not independently reproduced during this mission. [3]

PrismML also reports 291 generated tokens/s with MTP on an H100 and 204
tokens/s on an RTX 4090, alongside high prompt-processing rates. Those figures
demonstrate that specialised ternary packing can be practical on existing
hardware, but they should not be generalised to arbitrary ternary architectures
or browsers. The demo repository further shows that practical downloads
include model-related and auxiliary artefacts beyond the headline model
footprint and that some formats require PrismML-specific llama.cpp support. [3]

Bonsai is therefore relevant to AETHER less as a model to copy than as evidence
that very aggressive sub-2-bit storage can coexist with useful large-model
behaviour. It does not demonstrate that 27B parameters are cheap to train, that
all operations remain ternary internally, that runtime memory equals 5.9 GB, or
that ternary networks automatically consume proportionately less energy.
AETHER should distinguish compressed files, packed weights resident in
memory, dequantisation buffers, activations, recurrent state, KV state, kernel
workspaces and optimiser states.

Microsoft’s BitNet gives older and more independently inspectable evidence for
native ternary computation. The official BitNet-b1.58-2B-4T has 2.4B parameters
and was trained on four trillion tokens. Microsoft’s repository supplies low-bit
CPU and GPU kernels; its GPU path packs low-bit values and uses hardware
integer-dot-product operations. Microsoft reports large CPU speed and energy
improvements relative to its chosen full-precision baselines, but those remain
implementation- and hardware-specific author measurements. [4]

“1.58-bit” is mathematically derived from log2(3)≈1.585 bits needed to identify one
of three equiprobable states. It is not a guarantee that a model file occupies
exactly 1.585 bits/weight: block scales, tensors, metadata, padding and packing
formats matter. That distinction also applies to Bonsai’s 1.76-bpw practical
format.

<PARSED TEXT FOR PAGE: 4 / 38>

Other compression tools remain complementary rather than mutually exclusive.
Deep Compression established a pruning, quantisation and entropy-coding
pipeline; QSGD quantises communicated gradients while analysing the
convergence/communication trade-off; low-rank parameterisations and LoRA
reduce adaptation state; hypernetworks generate parameters from smaller
learned representations; and QAT allows optimisation to adapt to quantisation
error. Entropy coding is excellent for storage and network transport but does not
necessarily reduce compute unless hardware consumes the compressed
representation directly. Unstructured sparsity has a similar caveat: zeros only
become valuable FLOP savings if kernels and hardware exploit them. [5]

Recurrence and adaptive computation. Universal Transformers established
recurrent weight sharing across depth, while Adaptive Computation Time
introduced learned halting. These directly address AETHER’s goal of increasing
effective depth without storing linearly more parameters. Modern looped-
transformer work continues to show that repeated application of a small shared
block can be competitive with deeper untied stacks on controlled reasoning
problems. The liabilities are sequential latency, optimisation instability and
“overthinking”: more recurrent iterations are not inherently better. [6]

The recent Tiny Recursive Model and Hierarchical Reasoning Model family
makes recurrence especially relevant. These models report striking
puzzle/algorithmic reasoning from parameter counts far below contemporary
LLMs. However, later TRM-related work shows that test-time stochastic
trajectories and voting can materially increase performance, and such results
should not be converted into a claim that a tiny model generally replaces a large
language model. [7]

For AETHER, the important hypothesis is narrower: repeated transformation of
compact state may be parameter-efficient on tasks requiring iterative
algorithms. This deserves testing on arithmetic, graph and state-machine
problems before natural language. Deep Equilibrium Models provide an even
more extreme form of depth reuse by defining a fixed point, but equilibrium
solving and stability make them less attractive than explicitly bounded
recurrence for the earliest AETHER experiments.

Modular architectures. Recurrent Independent Mechanisms are one of the
closest conceptual predecessors: several recurrent mechanisms evolve mostly
independently, compete for relevance and communicate sparsely through
attention. Routing Networks recursively select functional blocks. Mixture-of-
Experts conditionally activates parameter subsets, while Mixture-of-Depths

<PARSED TEXT FOR PAGE: 5 / 38>

conditionally allocates computation to token positions under a bounded compute
budget. These systems mean that “independent neural modules which
communicate and activate dynamically” is established prior art, not a novel
mechanism in itself. [8]

AETHER can still contribute something original if it demonstrates replacement-
tolerant modules, explicitly budgeted latent communication, variable
physical placement, topology dropout and independently versioned latent
interfaces under controlled resource metrics. That is a considerably stronger
claim than ordinary conditional computation.

Graph neural networks and message-passing networks are another major prior-
art family. At an abstract level, an AETHER packet network can be represented as
a dynamic graph whose node functions update latent states from incoming
messages. The distinguishing question is whether AETHER learns a useful sparse
computational graph under changing resources rather than simply applying
conventional synchronous GNN rounds.

Alternative sequence paradigms. Mamba’s selective state-space model offers
linear-time sequence processing with input-dependent state dynamics; RWKV
combines highly parallel training with recurrent inference. Both deserve
stronger AETHER baselines than a transformer alone because they naturally
maintain compact recurrent state instead of a KV cache growing with context. [9]

Liquid/CfC networks, reservoir computing, echo-state networks, spiking/event-
driven networks, predictive coding, neural cellular automata, differentiable
interpreters, neural-symbolic systems, Forward-Forward learning, Hebbian
updates and neuroevolution are plausible secondary branches. None should be
adopted because it sounds biologically or computationally exotic. Their value is
conditional: cellular automata are attractive for shared local rules and topology
variation; event-driven computation is attractive where activations are genuinely
sparse; reservoirs can make training extremely cheap when fixed random
dynamics suffice; spiking systems become compelling mainly where event-driven
hardware exists; differentiable interpreters are powerful when task structure is
algorithmic.

Distributed/decentralised AI. Petals/Hivemind are the key baseline for
collaborative Internet inference. Petals decomposes existing large transformers
into hosted blocks and chooses server chains while coping with volunteers
disconnecting. It proves that WAN-scale neural inference is possible but
simultaneously illustrates the problem AETHER seeks to avoid: an architecture

<PARSED TEXT FOR PAGE: 6 / 38>

not designed around the network must carry its sequential layer structure onto
the network. [10]

DiLoCo is more strategically important for AETHER training. Rather than
synchronising every step, workers perform many local AdamW steps and
communicate through a slower outer optimiser. DeepMind reports an eight-
worker C4 experiment that matched synchronous training while communicating
approximately 500× less, and reports robustness to resources becoming available
and unavailable. This supports coarse-grained distributed optimisation much
more strongly than fine-grained gradient exchange. [11]

Hivemind, OpenDiLoCo, Streaming DiLoCo, DisTrO and Prime Intellect’s
INTELLECT line push similar questions of asynchronous, heterogeneous and
globally distributed training. They are useful references for coordination,
averaging, compression and verification, but they generally distribute
conventional models or optimisers rather than make changing Internet topology
a learned architectural primitive.

Volunteer-computing systems such as BOINC and Folding@home are informative
chiefly as counterexamples to fine-grained neural networking: their greatest
success comes from large independent work units with low synchronisation
frequency. That pattern argues for module training, evaluation, synthetic-data
generation and checkpoint validation as suitable volunteer workloads, while
millisecond-scale neural hops across volunteer nodes are intrinsically less
attractive.

Browser precedent. LLMlet is exceptionally relevant. It is a browser-based
llama.cpp runtime using WebAssembly/WebGPU and WebRTC via PeerJS; its
demo can be delivered through GitHub Pages. Browsers can distribute portions of
a model between peers. Its documented limitations include sequential evaluation
of distributed chunks, no parallel inference, per-peer layer memory
requirements, only one client in the described architecture, reliance on public
PeerJS signalling and no TURN relay in the demo. [12]

The existence of LLMlet materially lowers the engineering novelty of “P2P LLM
execution in browser tabs”, but strengthens the case for a genuinely network-
trained architecture in which module boundaries, packet sizes and execution
paths were selected for Internet conditions from the beginning.

Internet mechanisms. TCP’s slow start/congestion avoidance, QUIC’s
multiplexed streams/flow control/migration, HTTP/3’s mapping onto QUIC

<PARSED TEXT FOR PAGE: 7 / 38>

streams and Named Data Networking’s Interest/Data, FIB, PIT and Content Store
mechanisms provide useful design elements. [13]

The mathematically meaningful AETHER mappings are:

                                                   Runtime/
Internet         Neural            Training        protocol
mechanism        mechanism         objective       meaning
Congestion       Maximum           penalty for     cap concurrent
window           outstanding       queue growth    packets
                 neural work
Backpressure     Reduce routing queue-             scheduler
                 into           weighted           slows/redirects
                 overloaded     routing loss       work
                 modules
TTL              Recurrent         hop/ponder      terminate
                 computation       penalty         runaway
                 budget                            cycles
QoS/priority     packet           value-per-cost   prioritise
                 utility/confiden objective        scarce
                 ce                                compute
QUIC streams     independent       none required   avoid one flow
                 logical                           blocking
                 inference                         another
                 flows
Path migration   rebind module     topology-       survive peer
                 to another host   dropout         changes
                                   training
NDN naming       immutable         interface/      request
                 module            version         module by
                 identity          constraint      hash/name
Content          local expert      reuse/caching   download
Store/CDN        cache             objective       once, execute
                                                   repeatedly
DHT/Kademlia     module/peer       usually none    distributed
                 discovery                         lookup
fragmentation    split large       packet-loss     bounded
                 latent/module     robustness      message

<PARSED TEXT FOR PAGE: 8 / 38>

                                                     Runtime/
Internet         Neural            Training          protocol
mechanism        mechanism         objective         meaning
                 transfer                            chunks
retransmission   redundant         expected-loss     retry only
/FEC             high-value        penalty           when worth
                 computation                         cost

The major conceptual insight is that the Internet’s “thin waist” should inspire
AETHER’s latent ABI, not a literal reimplementation of TCP inside a neural
network.

Packet-switched intelligence, mathematical formulations and
candidate architectures
A minimal latent packet can be defined as



where is the semantic payload, is a logical address or route distribution,
identifies quantisation precision, is the remaining hop/compute budget, is
priority/confidence, identifies interface semantics and carries trace identity.

Module , with private recurrent state , performs



where includes route logits, confidence and a stopping probability.

A central differentiable router can use



Soft routing gives clean gradients but executes several modules. Hard top-
routing can use a straight-through estimator or Gumbel-softmax; policy-
gradient/actor–critic routing is another option when route choices must be truly
discrete. Soft routing should be regarded as a training scaffold, not necessarily
the deployment mechanism.

The objective should price resources explicitly:

<PARSED TEXT FOR PAGE: 9 / 38>

This lets AETHER discover a Pareto frontier rather than maximising accuracy and
retrospectively calling whichever model is smallest “efficient”.

Physical placement is a separate optimisation. Given logical module and
candidate physical host ,



subject to capability, version and trust constraints. A logical route might
therefore remain encoder → module7 → module2 → decoder while those functions
migrate between a CPU thread, WebGPU, another browser tab or a peer.

For asynchronous packets, attach age . A simple experiment can supply age as an
input and optionally discount stale messages by . Genuine convergence
guarantees would require bounded-delay and optimiser assumptions and should
not be claimed from this heuristic.

Aggregation alternatives include sum/mean pooling, attention over received
packets, recurrent mailbox queues, commutative set encoders, learned
blackboards or CRDT-like state for specific additive statistics. Merge operations
should preferably be permutation-tolerant if asynchronous arrival is expected.

At least twelve distinct candidate families are worth keeping:

          Archite                         Funda
          cture         Tiny              mental/             Cheape
          and        experi Main          enginee Closest     st
Candid    trainin    mental attracti      ring    researc     falsifica
ate       g           target on           risk    h           tion
Packet-   8–16       0.5–2M     Direct    routing   RIMs,     proced
switch    recurre   parame      test of   collaps   routing   ural
ed        nt         ters, 1–   core      e;        nets,     arithm
recurr    MLP/G       8 hops    thesis    sequent   ACT       etic/gra
ent       RU                              ial                 ph
networ    module                          overhe              suite;
k         s;                              ad                  abando
          router                                              n if tied
          selects                                             recurre
          module                                              nt
          per                                                 baselin
          hop;                                                e wins
          end-to-                                             at

<PARSED TEXT FOR PAGE: 10 / 38>

         Archite                      Funda
         cture         Tiny           mental/              Cheape
         and        experi Main       enginee Closest      st
Candid   trainin    mental attracti   ring    researc      falsifica
ate      g           target on        risk    h            tion
         end BP                                            matche
                                                           d
                                                           budgets
Ternar   Native/     1–5M excepti     kernels    BitNet/   compar
y        QAT              onal        /          Bonsai    e
neural   ternary          weight      dequan               FP32→
swarm    module           density     tisation             QAT/na
         s and                        ;                    tive
         quantis                      unstabl              ternary
         ed                           e                    ;
         messag                       trainin              abando
         es                           g                    n
                                                           without
                                                           measur
                                                           ed
                                                           memor
                                                           y/runti
                                                           me
                                                           advant
                                                           age
Event-   Activat    0.5–2M FLOP/      sparse     RIMs,     state/
driven   e only       active energy   executi    MoD,      event
modul    on          sparse reducti   on may     spiking   streams
ar       relevan             on       not                  ;
networ   t                            map                  require
k        events/t                     efficien             ≥2×
         hreshol                      tly to               activati
         ds                           hardwa               on
                                      re                   reducti
                                                           on near
                                                           equal
                                                           accurac
                                                           y

<PARSED TEXT FOR PAGE: 11 / 38>

           Archite                       Funda
           cture         Tiny            mental/             Cheape
           and        experi Main        enginee Closest     st
Candid     trainin    mental attracti    ring    researc     falsifica
ate        g           target on         risk    h           tion
Neural     Shared     50k–1M topolog     long      NCA/      maze/
cellula    cell        shared y-         commu     GNN       reacha
r          rule       weights flexible   nicatio             bility
Interne    over               and        n                   OOD
t          changi             highly     diamet              graph
           ng                 tied       er                  sizes
           graph
           neighb
           ourhoo
           ds
Neural     module      10–50 emerge      non-      multi-    multi-
ecolog     s earn     module nt          station   agent/    task
y          budget/         s allocati    arity     neuroe    proced
           reward            on/spec     and       volutio   ural
           and               ialisatio   compat    n         ecology
           speciali          n           ibility             ; reject
           se                            drift               if
           indepe                                            explicit
           ndently                                           router
                                                             works
                                                             as well
Elastic    rando        8–32 directly    redund    dropou    test 0–
intellig   m          module trains      ancy      t,        50%
ence       module          s churn       can       stochas   remove
           dropou            toleran     waste     tic       d
           t/duplic          ce          capacit   depth,    module
           ation/ca                      y         MoE       s
           pacity                                  expert
           during                                  dropou
           trainin                                 t
           g
Multi-     fast       0.5–3M reduces stale         hierarc   mixed-
speed      core              average cross-        hical/    timesca

<PARSED TEXT FOR PAGE: 12 / 38>

          Archite                         Funda
          cture         Tiny              mental/               Cheape
          and        experi Main          enginee Closest       st
Candid    trainin    mental attracti      ring    researc       falsifica
ate       g           target on           risk    h             tion
hierarc each                   comput     timesca    clockw     le state
hy      step;                  ation      le state   ork        trackin
        slower                                       RNNs       g
        module
        s every
        steps/ev
        ents
Adapti    router       1–5M resourc       kernel     QAT/       simulat
ve        selects           es            fragme     mixed      ed
precisi   weight/           follow        ntation;   precisio   quantis
on        activati          difficult     policy     n          ers
          on/mes            y             may                   first;
          sage                            collaps               reject if
          precisio                        e                     one
          n                                                     precisio
                                                                n
                                                                always
                                                                wins
Stream    residen      1–5M    very       downlo     adapter    HTTP-
ed        t core     residen   low        ad         s, MoE,    cache
capabil   downlo          t+   persiste   latency,   NDN        simulat
ities     ads        experts   nt         cache                 or;
          immuta               storage    churn                 require
          ble                                                   sufficie
          speciali                                              nt
          sts on                                                reuse to
          deman                                                 amortis
          d                                                     e
                                                                weights
Proced    hypern      0.5–5M storage      generat    HyperN generat
ural/     etwork     generat →comp        ion        etwork e task
genera    generat          or ute         may        s      adapter
ted       es                  trade       cost              s;

<PARSED TEXT FOR PAGE: 13 / 38>

          Archite                          Funda
          cture          Tiny              mental/               Cheape
          and         experi Main          enginee Closest       st
Candid    trainin     mental attracti      ring    researc       falsifica
ate       g            target on           risk    h             tion
modul     adapter                          more                  compar
es        s/tiny                           than                  e
          module                           storage               bytes+F
          s from                                                 LOPs
          codes                                                  directly
Conten    signed      archite   reprod     mainly IPFS/          cache/
t-        module       cture-   ucibilit   enginee NDN/          failover
addres    hash        indepe    y and      ring    Petals        bench
sed       defines      ndent    relocat    novelty               mark
expert    logical               ability
cache     expert;
          execute
          local/re
          mote
          copy
Local-    local       0.5–2M asynch        poor       DNI/       compar
critic    losses/s           ronous        gradien    predicti   e
learnin   yntheti            learnin       t          ve         against
g mesh    c                  g             predicti   coding     exact
          gradien                          on can                BP; fail
          ts with                          drift                 if
          periodi                                                frequen
          c                                                      t full
          compat                                                 sync is
          ibility                                                needed
          distillat
          ion

The best long-term combination is likely elastic + packet recurrent + event-
driven + later low-bit precision, but that combined system should not be built
until its components independently justify themselves.

A central router is the correct first architecture because it provides interpretable
routing and clean global supervision. Decentralised routing should be a later

<PARSED TEXT FOR PAGE: 14 / 38>

experiment. Evolutionary routing is even later because route optimisation by
population search can consume far more samples than gradient-trained policies.
Graph-based message passing is useful when topology itself carries semantic
meaning. Attention routing is the strongest baseline because it provides smooth
training.

Learned addressing can be explicit module IDs, key-query similarity or content
names. A hybrid is attractive: each module has a learned key embedding plus
immutable version identity. Semantic route selection uses the embedding;
runtime placement uses the immutable identity.

TTL should serve two roles: an absolute hard safety cap and a differentiable
budget penalty. The system should never depend on a learned stop head alone to
prevent infinite recurrence.

Specialisation must be measured rather than inferred from visual routing plots.
Useful metrics include mutual information between task type and selected
module, module-output functional diversity, loss increase after removing each
module, redundancy under duplication and cross-task interchangeability.

Hardware, network, free compute, browser, GitHub and
streaming feasibility
For parameters represented at bits, ideal raw storage is




The following table is arithmetic, not a hardware benchmark:

                                            theore
                                              tical
                                            ternar
Param             FP16/                           y   1.76
 eters    FP32    BF16     INT8     INT4    1.585b    bpw binary
  100k 0.4 MB 0.2 MB 0.1 MB          0.05    0.020    0.022   0.013
                                      MB       MB       MB      MB
   1M     4 MB    2 MB     1 MB 0.5 MB        0.20     0.22   0.125
                                               MB       MB      MB
   5M    20 MB   10 MB     5 MB 2.5 MB        0.99     1.10   0.625
                                               MB       MB      MB
  10M    40 MB   20 MB    10 MB     5 MB      1.98     2.20    1.25

<PARSED TEXT FOR PAGE: 15 / 38>

                                            theore
                                              tical
                                            ternar
Param             FP16/                           y    1.76
 eters    FP32    BF16      INT8    INT4    1.585b     bpw binary
                                               MB       MB      MB
  25M      100    50 MB   25 MB      12.5     4.95     5.50   3.125
           MB                         MB       MB       MB      MB
  50M      200      100   50 MB    25 MB      9.91    11 MB    6.25
           MB       MB                         MB               MB
 100M      400      200      100   50 MB     19.81    22 MB    12.5
           MB       MB       MB                MB               MB
 500M     2 GB     1 GB      500      250   99 MB       110    62.5
                             MB       MB                MB      MB
    1B    4 GB     2 GB     1 GB      500      198      220     125
                                      MB       MB       MB      MB

Those are only raw parameters. Live inference adds activations, recurrent
state/KV cache, tensor metadata, alignment, low-bit block scales, temporary
unpacking/dequantisation buffers, kernel workspace and runtime overhead.

Full training is much larger. An illustrative mixed-precision AdamW setup using
FP16/BF16 parameters and gradients, FP32 master weights and FP32 first/second
moments is roughly 16 bytes/parameter before activations, although
implementations differ. That implies approximately 1.6 GB for 100M parameters
and 16 GB for 1B parameters before activation memory. Optimiser quantisation,
sharding, recomputation and different optimisers can reduce this.

For dense layers where almost all weights participate once per token, an
approximate accounting rule is:



FLOPs/token and



for forward plus backward. Attention, routing, recurrence and sparsity alter this
substantially. An eight-hop recurrent model can easily have fewer stored
parameters yet more inference FLOPs than a larger feed-forward model.

<PARSED TEXT FOR PAGE: 16 / 38>

The hardware implications are therefore:

Environment                      Sensible AETHER research use
CPU, 8 GB RAM                    R0–R4 tiny/medium procedural
                                 models; sub-100M comfortable
                                 target; compact larger inference
                                 possible
CPU, 16 GB                       broad research sweeps,
                                 streaming data, modest full-
                                 precision training
modern iGPU                      useful WebGPU/native tests;
                                 shared-memory contention
                                 matters
4 GB VRAM                        0.5–50M research models
                                 comfortably; larger models
                                 depend heavily on
                                 sequence/batch/optimizer
8 GB VRAM                        broad 1–100M training and
                                 much larger quantised
                                 inference
12 GB VRAM                       comfortable research-scale
                                 training; useful kernel
                                 experiments
16 GB cloud GPU                  more than sufficient for
                                 AETHER-0/R3; allows larger
                                 baselines
24 GB cloud GPU                  useful for serious scaling
                                 studies, not required for early
                                 work
smartphone                       inference/very small adaptation;
                                 thermals/background
                                 restrictions dominate
multiple browsers                heterogeneous nodes; never
                                 treat aggregate memory as
                                 equivalent to unified VRAM

<PARSED TEXT FOR PAGE: 17 / 38>

No throughput figure should be predicted without hardware measurement
because kernels, memory bandwidth and operator support dominate theoretical
FLOPs.

Network economics. For bytes over bits/s,



Representative one-way payload serialisation:

   payload        1 Mbps      10 Mbps       100 Mbps       1 Gbps
       64 B       0.51 ms     0.051 ms      0.005 ms    0.0005 ms
      256 B       2.05 ms     0.205 ms      0.020 ms      0.002 ms
      512 B       4.10 ms     0.410 ms      0.041 ms      0.004 ms
       1 KB       8.19 ms     0.819 ms      0.082 ms      0.008 ms
       4 KB       32.8 ms      3.28 ms      0.328 ms      0.033 ms
      16 KB       131 ms       13.1 ms       1.31 ms      0.131 ms
      64 KB       524 ms       52.4 ms       5.24 ms      0.524 ms

These numbers exclude protocol headers, encryption, queuing, loss and RTT.
With a 100 ms RTT, tiny remote modules can be overwhelmingly latency-bound
even at fast bandwidth.

The remote-execution break-even condition is:



Sequential execution across remote hops is approximately the sum of those
terms across ; this is the fundamental problem with reproducing a deep
sequential neural network over the public Internet.

Parallel fan-out can overlap RTT but increases bytes and straggler exposure.
Speculative redundant execution can reduce tail latency but multiplies resource
consumption. Prefetching and local caching are therefore disproportionately
valuable.

For a reusable downloaded module of bytes versus activation exchange of bytes
per call, an approximate cache criterion is

<PARSED TEXT FOR PAGE: 18 / 38>

where is expected future reuse, before latency/failure corrections. Small
specialist modules will often be better downloaded once and then executed
locally.

A network simulator should sweep bandwidth 1 Mbps–1 Gbps, RTT 1–300 ms,
loss, burst loss, jitter, queue delay, 0–50% node churn, heterogeneous compute,
geographic RTT distributions and mobile state changes. Test sequential, parallel,
local, hybrid, cached, prefetched, speculative and redundant schedules. The
logical model should remain identical throughout.

Browser execution. WebGPU now gives browsers general GPU compute in
secure contexts, including worker access on supporting implementations. ONNX
Runtime Web supports WASM and WebGPU and also exposes WebNN support;
Transformers.js directly supports browser model execution and WebGPU.
WebRTC provides encrypted browser-to-browser DataChannels for arbitrary
application data. [14]

Browser capability remains heterogeneous. ONNX Runtime describes
WebGPU/WebNN support as execution-provider choices with differing
operator/device support, and WebGPU features can vary even when WebGPU
itself exists. Transformers.js still advises capability awareness around WebGPU.
[15]

A static AETHER site can therefore load immutable weights, cache modules,
execute inference using WebGPU or WASM and establish P2P channels. It cannot
guarantee remote-peer connectivity without some discovery/signalling
mechanism. STUN usually assists NAT mapping, while TURN relays are necessary
for cases where direct connectivity fails. LLMlet’s public demo demonstrates
precisely this distinction: GitHub Pages can host the application, but PeerJS
signalling is still external infrastructure and absence of TURN prevents some
connections. [16]

The browser runtime should use capability negotiation:

WebGPU specialised kernel → ONNX/WebGPU → WASM SIMD/threads → CPU fallback

with explicit memory budgets and an entirely local mode. Downloaded modules
should preferably be tensor artefacts interpreted by a fixed trusted runtime
rather than arbitrary JavaScript/WASM.

Legitimate zero-cost compute. Google explicitly states that free Colab resources
are discretionary: GPU/TPU types and limits vary, usage limits are unpublished
and a free notebook can run for at most 12 hours depending on availability and

<PARSED TEXT FOR PAGE: 19 / 38>

usage. Colab must therefore be treated as opportunistic, not as guaranteed
infrastructure. [17]

Kaggle currently has some conflicting documentation because older notebook
pages still mention P100 hardware. Kaggle announced that P100 availability
ended on 15 September 2026 and identifies T4×2 as the remaining GPU notebook
option, with two 16 GB T4 GPUs. Another Kaggle resource states up to 30 GPU
hours per week, but account-visible quotas should be treated as authoritative
because these allowances can change. [18]

Hugging Face ZeroGPU currently uses shared RTX Pro 6000 Blackwell capacity: its
documentation describes 48 GB “large” and 96 GB “xlarge” allocations, but free
accounts have only five GPU-minutes/day and eligibility conditions apply to
hosting ZeroGPU Spaces. That makes it excellent for short
reproducibility/inference tests and unsuitable as AETHER’s primary free training
resource. [19]

GitHub Actions standard hosted runners are free for public repositories. Current
normal Linux runners expose four CPU cores, 16 GB RAM and 14 GB SSD, while
Actions limits cap a hosted job at six hours. This is excellent for deterministic CPU
tests, builds, benchmarks and artefact verification, but sustained training purely
to exploit “unlimited” public CI would be contrary to the project’s resource
philosophy and could run into acceptable-use concerns. [20]

Personal GitHub Free accounts currently include 120 Codespaces core-hours and
15 GB-month storage per month. Since usage is measured in core-hours, a two-
core Codespace spends two included core-hours per wall-clock hour. [21]

The correct interrupted-training design is platform-independent: checkpoint
parameter state, optimiser state, RNG state, data cursor/provenance and
experiment configuration frequently enough that losing a notebook is routine.
Never use artificial keep-alives, account farming, chained CI designed to evade
limits or covert volunteer computation.

GitHub-native distribution. GitHub Pages currently recommends a 1 GB source
repository, limits a published site to 1 GB, has a soft 100 GB/month bandwidth
limit and a ten-builds-per-hour soft limit for standard Pages builds. [22]

The architecture should therefore use GitHub as control/distribution
infrastructure, not a neural compute backend:

Git repository:
  source, docs, manifests, experiment configs, small results

<PARSED TEXT FOR PAGE: 20 / 38>

GitHub Releases:
  immutable versioned model modules/checkpoints

GitHub Pages:
  static browser runtime and release index

GitHub Actions:
  tests, hashes, reproducibility checks, benchmark smoke tests

Issues/Discussions/PRs:
  research governance and candidate review

Each module manifest should identify its cryptographic content hash, semantic
interface version, tensor schema, precision, training provenance, licence,
expected runtime capabilities and evaluation results. Sign release manifests;
verify them before execution; cache by hash.

A completely static local runtime is plausible. A completely static robust
distributed runtime is not, because peer discovery, NAT traversal and relay
availability require services somewhere. AETHER can have zero dedicated
project servers while still relying on standard STUN/TURN/signalling
infrastructure.

Streaming datasets. Hugging Face Datasets supports streaming=True; its
documentation illustrates this with the approximately 45 TB English FineWeb
split, which can be iterated without downloading the entire corpus. Hugging Face
also documents HTTP range requests and progressive Parquet row-group
streaming. [23]

The project should persist only what reproducibility requires: checkpoint,
optimiser state if resuming training, RNG states, upstream dataset revision, exact
shard identifiers, stream/row position, tokenizer hash, filter/dedup version,
curriculum state, experiment configuration and evaluation results.

A streaming run is not automatically deterministic. Exact resume requires
immutable upstream revisions and stable ordering. If remote shards change, the
original sample sequence is irrecoverable even with the same random seed.

Online deduplication can retain hashes, Bloom filters or MinHash-like sketches
instead of documents. Forgetting can be mitigated through a small replay

<PARSED TEXT FOR PAGE: 21 / 38>

reservoir, exemplars, distilled replay, regularisation or procedurally regenerated
tasks, although none perfectly preserves a lost data distribution.

For R1–R4, streamed Internet text is unnecessary. Procedural tasks are superior
because labels are exact, difficulty is controllable, arbitrary quantities can be
regenerated from seeds and contamination is almost absent.

Learning, security, benchmarking and scientific controls
Global backpropagation remains the correct reference optimiser even though
AETHER ultimately wants looser coupling. Removing it prematurely would make
it impossible to know whether the architecture is weak or the learning rule is
weak.

Synthetic gradients/Decoupled Neural Interfaces are the most direct prior art for
modules that update without waiting for downstream computation. Their central
trade-off is that a learned predictor estimates the missing downstream gradient;
this enables decoupling but does not make credit assignment disappear. Direct
feedback alignment replaces exact transpose feedback with simpler feedback
pathways. Forward-Forward uses separate positive/negative forward passes and
local goodness functions. Predictive-coding formulations can approximate
gradient descent under assumptions. [24]

AETHER’s learning progression should therefore be:

   1. exact end-to-end backpropagation;
   2. local auxiliary losses while preserving global loss;
   3. synthetic-gradient/local-critic modules;
   4. periodic compatibility distillation;
   5. independent module optimisation between synchronisations;
   6. local-SGD/DiLoCo-like coarse global updates;
   7. fully asynchronous learning only if the previous stage succeeds.

A fixed latent interface does not guarantee semantic compatibility. A replacement
module may output the correct shape and dtype while encoding an entirely
different representation. Compatibility testing should therefore use public anchor
tasks, latent-statistic constraints, functional distillation, behavioural tests and
explicit interface versions.

A potential compatibility objective is

<PARSED TEXT FOR PAGE: 22 / 38>

where appropriate. Exact latent matching may be unnecessarily restrictive;
functional equivalence on downstream anchors is often the stronger criterion.

Security. The P2P architecture must assume peers, modules, checkpoints and
training updates are malicious. A hash says “this is exactly artefact X”, not
“artefact X is safe”. A signature says “key Y endorsed X”, not that its computation
is correct.

Separate four trust layers:

Layer                  Question                Control
Identity integrity     Is this the expected    content hash,
                       artefact/peer?          signatures,
                                               authenticated
                                               handshake
Execution safety       Can it exceed local   browser sandbox,
                       privileges/resources? fixed runtime,
                                             memory/CPU/GPU/ne
                                             twork caps
Semantic trust         Does it behave as       benchmark suite,
                       expected?               quarantine,
                                               reproducible
                                               evaluation
Resource trust         Can it exhaust the      quotas, TTL, queue
                       system?                 limits, packet-size
                                               limits, cancellation

Candidate neural updates should never become trusted releases directly from a
permissionless swarm. They should enter quarantine, undergo deterministic
evaluation and only be promoted by a trusted release process.

Latent packets are not anonymous. Intermediate activations can encode input
information. Transport encryption prevents network eavesdropping but cannot
hide the activation from the remote peer that computes on it. Sensitive prompts
therefore require local-only execution unless a stronger privacy technique is
explicitly validated.

Sybil attacks are especially relevant to voting-based verification: an attacker who
controls many nominal identities can dominate majority voting. Reputation, rate
limits, trusted admission, stake or externally verifiable computation can help, but
early AETHER should simply avoid depending on untrusted majority consensus.

<PARSED TEXT FOR PAGE: 23 / 38>

Distributed training additionally faces model poisoning, gradient poisoning,
targeted backdoors and stale/replayed updates. Robust aggregation, clipping and
anomaly detection are useful but imperfect. Content hashes and signed
checkpoint DAGs make rollback and provenance auditable.

Benchmark ladder. Start with controlled tasks before language:

      arithmetic and modular arithmetic;
      Boolean logic;
      sequence copy/reversal/permutation;
      finite-state tracking;
      sorting;
      graph reachability;
      shortest paths;
      pattern transformation;
      algorithmic execution;
      CLRS-style algorithmic tasks;
      compositional grammar;
      program-execution prediction;
      synthetic language;
      only later, natural-language modelling.

CLRS provides a standard collection of algorithmic reasoning tasks and is a useful
bridge from synthetic problems to structured generalisation. [25]

Required baselines are a small MLP, GRU/LSTM, transformer, weight-tied/looped
transformer, message-passing GNN and conventional modular network.

Every positive claim needs several independent budget matches because no
single matching criterion is sufficient:

Comparison                         What is fixed
parameter matched                  same stored trainable
                                   parameter count
inference-FLOP matched             same expected deployed FLOPs
training-FLOP matched              same optimisation budget
memory matched                     same deployed peak memory
data matched                       same number/distribution of
                                   examples

<PARSED TEXT FOR PAGE: 24 / 38>

Comparison                            What is fixed
wall-clock matched                    same elapsed training time
communication matched                 same transmitted bytes
energy matched                        same measured energy where
                                      obtainable

Report accuracy and loss together with sample efficiency, convergence, OOD
difficulty scaling, bytes of weights, active parameters, measured runtime, peak
RAM/VRAM, message bytes, end-to-end latency, fault tolerance, precision
degradation, recurrence-depth curves, module-removal curves and measured
energy where device counters make it credible.

“Intelligence per byte” should not be a single mystical scalar. Better to publish
Pareto curves such as accuracy versus deployed MB, accuracy versus inference
FLOPs, accuracy versus joules and accuracy versus network KB.

Use at least five seeds for tiny inexpensive experiments, uncertainty intervals and
explicit failure thresholds. A routing result that appears in one seed is not a
scientific result.

Mandatory ablations include fixed/random/learned routing; router removed;
recurrent state removed; fixed versus adaptive hop count; packet dimensions
from roughly 16–256; packet FP16/int8/int4/ternary; module count; module
dropout from 0–50%; delayed/stale messages; physical topology churn; route-
entropy regularisation; module identity shuffling; compression with and without
specialised kernels; and local versus simulated remote scheduling.

Prioritisation, AETHER-0, roadmap and repository structure
Using 1=weak and 5=strong, with an unweighted mean so the judgement remains
inspectable:

                                                       Neg
                                                       ativ
                                             Fau          e-
Arc                       Lo                    lt      res
hite    Sci No    Fea      w    Me    Co Bro tole Sim ult
ctu    enc velt   sibl   cos    mo    m wse ran plic val           Me
re        e  y       e      t    ry   ms   r   ce  ity   ue        an
ela      5    4      5     5     4      4     5       5   4    5   4.6
stic

<PARSED TEXT FOR PAGE: 25 / 38>

                                                       Neg
                                                       ativ
                                             Fau          e-
Arc                       Lo                    lt      res
hite    Sci No    Fea      w    Me    Co Bro tole Sim ult
ctu    enc velt   sibl   cos    mo    m wse ran plic val       Me
re        e  y       e      t    ry   ms   r   ce  ity   ue    an
mo
dul
e
poo
l
pac      5   3      5      5     4     4    5    3    4    5   4.3
ket-
rec
urr
ent
neu      5   4      3      5     5     3    5    5    2    5   4.2
ral
cell
ula
r
mu       4   3      4      5     4     5    5    4    3    4   4.1
lti-
spe
ed
loc      5   4      3      4     4     5    4    5    2    5   4.1
al-
crit
ic
me
sh
eve      4   3      4      5     4     5    4    4    3    4   4.0
nt-
dri
ven
stre     3   2      5      5     5     3    5    4    4    4   4.0

<PARSED TEXT FOR PAGE: 26 / 38>

                                                       Neg
                                                       ativ
                                             Fau          e-
Arc                       Lo                    lt      res
hite    Sci No    Fea      w    Me    Co Bro tole Sim ult
ctu    enc velt   sibl   cos    mo    m wse ran plic val         Me
re        e  y       e      t    ry   ms   r   ce  ity   ue      an
am
ed
cap
abil
itie
s
ter      4    3     4      4     5     5    3    4     3     4   3.9
nar
y
sw
ar
m
ada      4    4     3      4     5     5    3    4     2     4   3.8
pti
ve
pre
cisi
on
gen      4    3     3      4     5     5    4    3     2     4   3.7
era
ted
mo
dul
es
neu      5    4     2      3     4     3    4    5     1     5   3.6
ral
eco
log
y

Best first experiment: an elastic packet-recurrent network, entirely local.

<PARSED TEXT FOR PAGE: 27 / 38>

Lowest-cost experiment: 8 tiny recurrent modules plus fixed/random/learned
routing on generated arithmetic and graph tasks.

Highest-risk/highest-reward: independent local-critic learning and neural
ecology.

Most technically ambitious: a permissionless elastic learning ecology whose
modules independently improve while maintaining a shared latent ABI.

Most promising long-term architecture: elastic event-driven packet recurrence,
later combined with adaptive precision and content-addressed capabilities.

Postpone: WAN-distributed learning, language models, permissionless training,
neuroevolution as primary optimiser and elaborate P2P discovery.

Reject unless evidence changes: designs whose resource advantage exists only
because cost is transferred to unaware users, because free-platform quotas are
circumvented, or because theoretical low-bit arithmetic has no corresponding
measured runtime advantage.

AETHER-0 proposed specification.

Modules:          8–16
Per-module params: ~32k–128k
Total params:        ~0.5–2M
Module type:         small GRU or gated residual MLP
Latent packet:       64D and 128D variants
Initial precision: FP32
Router:         central learned top-1/top-2 + fixed/random controls
Depth:          1–8 hops
State:         private recurrent state per module
Halting:         learned stop + hard TTL
Robustness:         0–30% module dropout during selected training runs
Loss:          task + FLOP/hop penalty; byte penalty later
Execution:         local only

The initial multitask generator should cover modular arithmetic, sequence
transformations, finite-state tracking, graph reachability/shortest path and
compositional routing tasks.

Suggested pre-registered project gate, explicitly a proposal rather than
literature fact: continue only if AETHER-0 either matches the strongest baseline
while using at most 50% of its deployed parameters or 70% of its inference
FLOPs, or improves held-out/OOD accuracy by at least 20% relative at equal

<PARSED TEXT FOR PAGE: 28 / 38>

resource budget, while losing fewer than ten absolute accuracy points under 25%
random module removal. The exact numerical threshold may be revised before
experiments start, but not after seeing results.


The R0–R8 programme should be:

                             Implement     Controls
                             ation/        and success
Phase         Hypothesis     resources     gate           Deliverable
R0 —          there is a     CPU           complete       literature,
feasibility   testable gap   research,     baselines/m    novelty
              not already    benchmark     etrics/prior   matrix,
              covered by     generators    art before     benchmark
              prior art                    code claims    protocol
R1 —          small          0.5–2M        matched        reproducibl
minimal       packet         parameters    MLP/GRU/ti     e
proof         modules        ,             ed             checkpoints
              learn          laptop/free   transforme     and five-
              useful         CPU/GPU       r/GNN          seed results
              computatio
              n
R2 —          learned        top-k         fixed/         path/
routing       routing        central       random         entropy/
              provides       router        router,        accuracy/
              value                        route-         FLOP
              beyond                       collapse       analysis
              fixed paths                  tests
R3 —          recurrent      depth         one factor     Pareto
recurrence    depth or       sweep;        changed at     curves
/compressi    low            then          a time
on            precision      ternary/QA
              independe      T; then
              ntly helps     message
                             quantisatio
                             n
R4 —          topology-      simulated     0–50%          fault
robustness    dropout        missing/slo   churn,         benchmark
              training       w/stale       controlled
              enables        modules       delays

<PARSED TEXT FOR PAGE: 29 / 38>

                            Implement      Controls
                            ation/         and success
Phase        Hypothesis     resources      gate          Deliverable
             graceful
             degradatio
             n
R5 —         same           ONNX/          native        static
browser      trained        WASM/          CPU/GPU       GitHub
             model          WebGPU or      reference     Pages-
             executes       custom                       capable
             practically    WGSL                         demo
             in browser
R6 —         at least one   2+             determinist   traffic/
distribute   realistic      explicitly     ic WAN        latency/
d            network        consenting     simulation    break-even
execution    regime         devices/We     and local-    report
             beats local    bRTC           only
             scheduling                    baseline
R7 —         modules        local          exact-BP      update/
distribute   can            critic/local   control,      compatibili
d learning   improve        SGD/DiLoC      staleness/p   ty protocol
             intermitten    o-like sync    oison tests
             tly without
             constant
             global BP
R8 —         earlier        synthetic      transforme    explicit
language     gains          language →     r,            language
             survive less   small real     RWKV/Ma       go/no-go
             structured     LM             mba, tied
             data                          recurrent
                                           model

A failure gate is as important as a success gate. An R-phase that fails should
generate a permanent failed-experiment record rather than quietly morphing
into a different hypothesis.

The repository should evolve approximately as follows without modifying it
during this research mission:

<PARSED TEXT FOR PAGE: 30 / 38>

README.md
PROJECT.md
AGENTS.md

research/
 literature-review.md
 annotated-bibliography.md
 prior-art.md
 novelty-matrix.md
 bonsai-compression.md
 hardware-models.md
 network-models.md
 free-compute.md
 browser-github.md

architecture/
 aether-0.md
 math.md
 latent-abi.md
 routing.md
 protocol.md
 security.md

experiments/
 R0/
 R1/
 R2/
 ...

training/
 streaming.md
 local-learning.md
 distributed-learning.md

benchmarks/
 methodology.md
 generators/
 baselines/

runtime/
 native/
 web/

<PARSED TEXT FOR PAGE: 31 / 38>

 p2p/

docs/
 decision-log/
 failed-experiments/
 reproducibility/
 results/

Experiments can use R<phase>.E<experiment>.v<revision>. Latent/module
interfaces should use semantic versions. Every model artefact should also have
an immutable cryptographic hash. Dataset streams need an upstream revision
plus generator/filter/tokeniser version. A published checkpoint should never be
overwritten; publish a new identity.

Open-ended exploration, novelty boundaries, failure
scenarios and AETHER Research Handoff
Several cross-disciplinary ideas are genuinely useful.

Telecommunications and information theory. A latent packet interface can be
treated as a learned communication channel. A rate–distortion formulation is
natural:



where estimates payload bitrate and is task distortion. This is a more rigorous
basis for “compact neural packets” than simply choosing 64 dimensions.

An information-bottleneck experiment can ask how few bits preserve sufficient
task state. Because routing itself conveys information, route IDs must be counted
as part of the channel budget.

Control theory. A distributed neural runtime is a dynamical system with queues.
If incoming work exceeds service capacity, queue length diverges regardless of
neural quality. Queue penalties or Lyapunov-inspired scheduling can therefore
be applied to maintain stability. This is a physical/runtime constraint, not an
analogy.

Distributed operating systems. AETHER modules resemble processes more than
neurons: immutable executable identity, private state, IPC, capabilities and a
scheduler. A microkernel-style runtime—with a tiny trusted scheduler and
untrusted modules—may be a better security architecture than allowing modules
to execute arbitrary code.

<PARSED TEXT FOR PAGE: 32 / 38>

Distributed databases. Eventual consistency is appropriate only for some neural
state. Immutable weights and manifests fit content-addressed/eventually
replicated storage well; an inference trajectory usually does not. CRDT ideas
might work for additive counters, resource statistics or certain distributed
memories, but should not be forced onto arbitrary latent state.

Computer architecture. Cache hierarchy is likely more valuable than
networking novelty. A module scheduler should think in terms of
registers/cache/RAM/local SSD/network: reuse the cheapest resident
representation first. This supports streamed capabilities and strongly argues
against repeatedly sending tiny activations over high-latency links.

Error-correcting codes. Immutable modules can use ordinary block integrity
plus chunk repair. Neural packets could add redundancy for high-value
computations, but indiscriminate FEC wastes bandwidth. Semantic redundancy—
running two different modules and comparing outputs—may be more valuable
than bit-level redundancy for untrusted compute.

Signal processing. Multi-rate computation has a strong mathematical basis:
slow-changing contextual state does not need updating at token frequency. A fast
local state plus slower specialist modules could reduce compute without
introducing WAN calls on every token.

Biology and artificial life — speculative. Sparse neural firing, multiple
timescales, local learning and developmental reuse motivate experiments, but
biology is not evidence that a digital Internet implementation will be efficient.
“Neural ecology” is scientifically interesting precisely because it can fail:
independently adapting modules may generate uncontrollable non-stationarity.

Developmental systems — speculative. Rather than store every specialist, a
compact developmental programme/hypernetwork might generate modules. This
only wins if generator+codes+generation FLOPs cost less than directly
storing/streaming modules. The comparison is measurable.

A potentially important conceptual inversion is to stop treating the packet as
“an activation travelling through a network” and instead treat it as a request for
transformation: a compact description of current problem state, desired
capability and budget. Modules would become services implementing learned
transformations. This is closer to a distributed OS or NDN than ordinary layer
sharding and may produce a cleaner separation between semantic routing and
physical placement.

<PARSED TEXT FOR PAGE: 33 / 38>

Novelty boundaries. The prior-art review means AETHER should not claim
novelty for dynamic neural routing, modular recurrence, P2P inference,
quantised communication, ternary networks, content-addressed model delivery
or variable compute depth separately. Relevant patent literature also predates
AETHER around packet-based neuromorphic systems and packet-routed neural
computation, so any patent/FTO assessment would require a dedicated legal
search. This research report is not a legal opinion.

Potential research originality would be demonstrated by a system that jointly
learns resource-priced routing, recurrent modular computation, topology
tolerance and a versioned latent interface, and then shows an empirical Pareto
improvement under independently controlled memory/compute/network
budgets.

The strongest reasons AETHER might fundamentally fail are:

      neural representations may be too entangled for independently
       replaceable modules;
      routing overhead may consume the savings from conditional computation;
      recurrent reuse may save bytes while losing latency/FLOP efficiency;
      low precision may accumulate error across recurrent hops;
      independently trained modules may drift semantically even with a fixed
       tensor schema;
      useful tasks may require global information that sparse local messaging
       transmits inefficiently;
      module redundancy needed for fault tolerance may erase memory
       advantages;
      Internet RTT may make remote sequential inference uneconomic at all
       useful module sizes;
      privacy may make remote latent execution unacceptable for sensitive
       inference;
      browser GPU kernels may lack the low-bit operations required to realise
       theoretical savings;
      procedural-task advantages may disappear on natural language;
      training costs may remain dominated by data and optimisation even when
       inference weights are tiny.

These are not edge cases; each should have a planned falsification experiment.

Standalone AETHER Research Handoff.

<PARSED TEXT FOR PAGE: 34 / 38>

The project investigates whether useful intelligence can arise from small
dynamically routed neural modules that communicate through compact latent
packets and can survive changing physical resources. The repository
https://github.com/itsnotalwin/Aether was empty when inspected on 4 December
2026. [1]

The current evidence-based architecture recommendation is not “build an LLM
distributed across the Internet”. It is: train a compact elastic recurrent modular
network locally; give it an explicit latent ABI, compute budget and topology-
dropout training; prove a resource-normalised advantage; then make its runtime
location-independent.

AETHER-0 should contain 8–16 GRU/MLP-like modules of roughly 32k–128k
parameters each, total 0.5–2M parameters, a 64/128-dimensional packet, central
learned router, 1–8 recurrent hops, hard TTL plus learned stop and module
dropout. Train in FP32 first. Evaluate arithmetic, modular arithmetic, state
tracking, sequence manipulation and graph reasoning. Use MLP, GRU,
transformer, weight-tied transformer, GNN and conventional modular baselines.

Do not introduce ternary weights before the architecture works. When
compression is tested, compare native/QAT ternary against FP32/FP16/INT8/INT4
and measure wall-clock, resident memory and energy as well as file size.
PrismML Bonsai 2.5 is current evidence that 27B weights can be packaged
extremely compactly—PrismML reports 5.9 GB and a 1.76-bpw format—but its
published benchmark and speed results should remain labelled author-reported.
[3] Microsoft BitNet provides the strongest open reference for native ternary
kernels. [5]

The logical module graph must be separate from its physical placement. Runtime
scheduling should decide whether a module runs locally, on GPU, from cache or
remotely. Remote execution is justified only when local compute saved exceeds
transfer, RTT, queueing, remote compute and failure cost.

The first distributed-runtime experiment must therefore be a deterministic
network simulator. WebRTC comes later. Browser execution is technically
feasible today through WebGPU/WASM/ONNX Runtime Web/Transformers.js,
while P2P DataChannels are available through WebRTC. [26] A reliable
distributed browser application nevertheless needs discovery/signalling and
often TURN relay capacity; zero dedicated AETHER servers does not mean zero
external infrastructure.

<PARSED TEXT FOR PAGE: 35 / 38>

Learning should begin with global backpropagation as the scientific reference.
Local auxiliary losses, synthetic gradients, predictive coding, Forward-Forward,
local SGD and DiLoCo-style outer synchronisation are research variables. An
asynchronous learning mechanism has only succeeded if modules remain
interoperable without frequent whole-network synchronisation.

GitHub should distribute source, static runtime, signed manifests and immutable
Releases. Pages’ present 1 GB site and soft 100 GB/month limits mean it must not
become a bulk model CDN without careful accounting. [22] Public Actions are
suitable for reproducibility tests and packaging, not a covert free training cluster.
[20]

Streaming training should pin dataset revisions and persist provenance/cursors
rather than corpora. Hugging Face already supports direct FineWeb streaming
and range/Parquet access. [23] Early research should nevertheless rely
predominantly on procedurally generated, executable and automatically verified
tasks.

Security is not optional. Hash and sign modules, but recognise that signatures
establish identity rather than correctness. Keep candidate updates quarantined
until evaluated. Run downloaded weights through fixed runtimes rather than
arbitrary executable modules where possible. Use explicit user consent and
resource limits. Treat latent packets as potentially private.

The roadmap remains R0 research → R1 local proof → R2 dynamic routing → R3
recurrence/compression → R4 topology robustness → R5 browser → R6 consenting
distributed execution → R7 distributed learning → R8 language. Language should
not be allowed to consume the project before R1–R4 establish that the underlying
architecture contributes something measurable.

The most important unresolved research questions are whether a latent ABI can
remain semantically stable through independent module updates; whether
routing produces true reusable specialisation rather than a disguised fixed
network; whether recurrent low-bit errors remain bounded; whether topology
dropout creates graceful replacement tolerance; whether mixed precision can be
learned without kernel fragmentation; and whether any realistic WAN regime
beats cached local execution.

The decisive first result is therefore modest but scientifically meaningful: show
whether packetised elastic recurrence is better than ordinary tied
recurrence when both are tiny, local, randomly initialised and trained on
the same procedurally generated tasks under matched resources. If the

<PARSED TEXT FOR PAGE: 36 / 38>

answer is no, the Internet should remain AETHER’s distribution mechanism
rather than its neural architecture. If the answer is yes, the project has a
defensible foundation for the much more ambitious stages that follow.



[1] itsnotalwin/Aether · GitHub

https://github.com/itsnotalwin/Aether

[2] [10] GitHub - bigscience-workshop/petals: 🌸   Run LLMs at home, BitTorrent-
style. Fine-tuning and inference up to 10x faster than offloading · GitHub

https://github.com/bigscience-workshop/petals

[3] PrismML — Introducing Ternary Bonsai 2.5 27B: Powering Agentic Coding and
Private Knowledge Work

https://prismml.com/news/bonsai-2-5-27b

[4] [5] GitHub - microsoft/BitNet: Official inference framework for 1-bit LLMs ·
GitHub

https://github.com/microsoft/BitNet

[6] Reproduce “Universal Transformers” with AI agents | OpenResearch

https://openresearch.sh/abs/1807.03819?paper=Universal+Transformers

[7] Probabilistic Tiny Recursive Model

https://arxiv.org/abs/2605.19943

[8] Recurrent Independent Mechanisms

https://arxiv.org/abs/1909.10893

[9] Mamba: Linear-Time Sequence Modeling with Selective State Spaces

https://arxiv.org/abs/2312.00752

[11] DiLoCo: Distributed Low-Communication Training of Language Models —
Google DeepMind

https://deepmind.google/research/publications/57039/

[12] [16] llmlet/README.md at main · ktock/llmlet · GitHub

https://github.com/ktock/llmlet/blob/main/README.md

<PARSED TEXT FOR PAGE: 37 / 38>

[13] TCP Congestion Control

https://www.rfc-editor.org/info/rfc5681/

[14] [26] WebGPU API - Web APIs | MDN

https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API

[15] Web | onnxruntime

https://onnxruntime.ai/docs/get-started/with-javascript/web.html

[17] Google Colab

https://research.google.com/colaboratory/faq.html?hl=en

[18] Sunsetting the NVIDIA Tesla P100 GPU on September 15, 2026 | Kaggle

https://www.kaggle.com/product-announcements/735239

[19] Spaces ZeroGPU: Dynamic GPU Allocation for Spaces · Hugging Face

https://huggingface.co/docs/hub/main/spaces-zerogpu

[20] Choosing the runner for a job - GitHub Docs

https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-
workflows-run/choose-the-runner-for-a-job

[21] Product usage included with each plan - GitHub Docs

https://docs.github.com/en/billing/reference/product-usage-included?
utm_source=openai

[22] GitHub Pages limits - GitHub Docs

https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-
limits

[23] Stream · Hugging Face

https://huggingface.co/docs/datasets/stream

[24] Universal transformers

https://patents.google.com/patent/US12536408B2/en

[25] Mixture-of-Depths: Dynamically allocating compute in transformer-based
language models

<PARSED TEXT FOR PAGE: 38 / 38>

https://arxiv.org/abs/2404.02258