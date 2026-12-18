# The method of evaluation

Written 2026-12-18, before the runs it describes, and brought in line with the draft of the paper the same day. Nothing
of the test below is measured yet. What exists is said so in the last column of each table.

## Context

Consider one card with a budget of memory smaller than the models that serve the requests.

$$
\begin{aligned}
&\underbrace{u \in U}_{\text{unit, a block of weights}},\quad \underbrace{b_u}_{\text{its bytes}},\quad \underbrace{t_u}_{\text{its load time}} &&\text{The weights of all models are divided into units.}\\
&\underbrace{\textstyle\sum_{u\ \text{on the card}} b_u + a \le B}_{\text{budget, weights and what is computed}} &&\text{Not all of them fit at once.}\\
&\underbrace{r_1, r_2, \dots}_{\text{requests}},\quad \underbrace{U(r) \subset U}_{\text{units a request uses}} &&\text{A request waits for every unit of its own that is not on the card.}
\end{aligned}
$$

A rule decides at each moment which unit to load and which to unload. The object of the study is the rule. The loader, the
units, the budget and the requests are the same for every rule.

The problem has two regimes.

| Regime | What fits | Where the wait arises | What helps |
| :--- | :--- | :--- | :--- |
| Between requests | every request fits $B$, the models together do not | in the pause before a request | a forecast of the next request |
| Inside a request | one request exceeds $B$ | while the request runs | a stream of units in their fixed order |

The library is made for the first. The second is reported in one experiment.

## Question

Can the moment of the next use be learned from past uses alone, with nobody naming the next request, well enough that
requests wait less in the same budget than under the rules known for containers?

## Metrics

The budget is the price of a rule, so every metric is given at each budget.

| Metric | Formula | Name in the literature | Counted now |
| :--- | :--- | :--- | :--- |
| Time of a request | from its start to its result, P50 and P95 over requests | latency | P50 by kind, P90 over all |
| Wait of a request | $W(r)=\sum_{u\in U(r)} \text{wait}(u)$, P50 and P95 over requests | stall time, lateness in FDP §2.2.2 | per kind, P50 and P90 |
| Time in the queue | from the arrival of a request to its start, when another one runs | | no |

Four more describe the loads ahead and are given only for the rules that make them.

| Metric | Formula | Name in the literature | Counted now |
| :--- | :--- | :--- | :--- |
| Accuracy | loads used before they left, over all loads | accuracy, FDP §2.2.1 | yes, `1 - loads_unused_share` |
| Pollution | uses that waited for a unit which a load ahead had evicted, over all uses | pollution, FDP §2.2.3 | no |
| Wasted memory time | $\dfrac{\sum_u b_u\,(\text{time on the card}-\text{time in use})}{B\cdot T}$ | normalized wasted memory time, Serverless in the Wild §5.2 | `idle_gib_s`, not normalized |
| Slowdown | the time of a request without its wait, over the same under Greedy-Dual | | no |

Given beside them. The data copied to the card in a run, the peak of the allocator, the pinned host memory, the share of
the wait spent inside the rule, and a check that every request returns the same output under every rule.

The main figure is the median wait against the budget, one line per rule. The lower line is the better rule.

## What is compared

All rows except Diffusers and the driver run inside the library on the same units, loader and budget.

| Row | What it is | State |
| :--- | :--- | :--- |
| Driver fallback | no manager. All models on the card, the driver moves the rest to shared system memory | not run |
| Diffusers, model offload | a whole model is copied when it is called | measured on the development set |
| Diffusers, group offload with streams | the next group of layers is copied ahead inside a model | measured on the development set |
| Keep-alive | a whole model stays a fixed time after its last request, the five minutes of Ollama compressed like the trace | not written |
| Greedy-Dual | FaasCache, formula (1). $\text{Priority}=\text{Clock}+\text{Freq}\cdot\text{Cost}/\text{Size}$, the lowest leaves, nothing loads ahead | not written |
| HIST | Serverless in the Wild §4.2. A histogram of idle times per unit, load at the 5th percentile, keep to the 99th, a margin of 10%, a fixed keep time when the histogram is flat | not written |
| predictive-offloading | this library, started with nothing and started from a history | measured on the development set |
| Clairvoyant | the library given the true moment of every future use, replayed from a recorded run. Not a lower bound | not written |

HIST predicts and does not weigh size or cost. Greedy-Dual weighs size and cost and does not predict. They are close to
the two halves of the library and not equal to them, so the parts of the library's own rule are also switched off one
at a time.

| Part switched off | What replaces it |
| :--- | :--- |
| the chance | every unit counts as certain |
| the weight of misses | 1 |
| the margin $\gamma$ | 1 |
| the term $q\,t_u/2$ | 0 |
| the yielding of two units that cannot both fit | none |
| the learned horizon | the plain load time |

JointServe, PipeSwitch, DeepPlan, WarmServe and SwapNet are not run. They need a server card or a cluster, and are named
in the related work.

### Constants of HIST moved to seconds

The source counts minutes, 240 bins over four hours. Here 240 bins keep their number and their width is set so that the
range covers a fixed multiple of the longest pause of the workload. The fixed keep time for a flat histogram is the same
range. One run at one budget repeats HIST with half and with twice the bin width.

## Models

| Set | Regime | Models | Use |
| :--- | :--- | :--- | :--- |
| Development | all fit together, 3.95 GiB | SD-Turbo, Whisper small, BLIP base | the rule and its constants were chosen here and are frozen |
| First test set | between requests | not chosen. Each model fits 8 GB, together they do not | all main results |
| Second test set | inside a request | the first set and Wan 2.1, whose text encoder of 10.6 GiB exceeds the card | one experiment at one budget |

Before anything else, each test set is loaded once to see that its pinned weights fit the 16 GB of the host.

## Requests

The requests replay the Azure Functions trace of 2021, which records the moment of every invocation. The trace of 2019
gives only counts per minute.

| Choice | Value | Fixed |
| :--- | :--- | :--- |
| Functions taken | as many as there are models, by a rule not chosen yet | in a commit before any run |
| Compression of time | one factor, not chosen yet | in the same commit |
| Selections | several random seeds of the same rule | in the same commit |
| Learning | the first half of a selection, the same for every rule | |
| Numbers | the second half only | |
| Announcement | none. A rule learns from past requests alone | |

Requests are served one at a time. One that arrives while another runs starts when that one ends.

A separate experiment adds a signal that names the model of a request some seconds before it. On-signal, which loads the
units the last request of that model used, is compared there with HIST on the delay from the signal and with the library.

## One run, one round, five rounds

| Level | What | Why |
| :--- | :--- | :--- |
| Sample | one request | the spread between requests is the subject, so calls are not averaged in windows |
| Run | one selection of functions, its second half, P50 and P95 | |
| Round | every row once, the rows interleaved | the laptop card drifts between sessions, 0.30 to 0.75 s for speech on the development set |
| Result | five rounds, the median of the five and the least and the largest | |

Recorded with each run. The commit, the driver, the budget, the size of a block, whether it began with a history.
The voice assistant that shares the card is off, and the script checks this before each run.

## What counts as a result

Written before the runs.

1. The floor is the distance between the least and the largest of the five rounds of one row.
2. A rule is ahead of another at a budget when its median wait is lower by more than the larger of the two floors, and
   the difference has the same sign for every selection of functions.
3. A difference inside the floor is written as not told apart.
4. Requests of one run share the state of the card and are not independent, so they are not resampled.
5. The constants of the library were chosen on the development set. No test run is used to change them.
6. A row where the library loses stays in the table.

## Order of work

| Step | State |
| :--- | :--- |
| Load each test set once and see that it fits the host | not done |
| Request time and wait at P95, the queue, pollution, normalized wasted memory time and slowdown in the output of the benchmark | not done |
| The rule as an interface, with HIST, Greedy-Dual, Keep-alive and On-signal behind it, each with tests | not done |
| The reader of the trace, the selection of functions and the compression of time | not done |
| Five rounds of all rows at three budgets on the first test set | not done |
| The clairvoyant replay of those runs | not done |
| The parts of the rule switched off one at a time | not done |
| The signal, the second test set, the sensitivity to the block size and to the compression | not done |

## Sources

- Hu, [JointServe](https://arxiv.org/abs/2610.19822), arXiv 2026. Groups of layers of several models under one budget, loaded ahead when the caller names the next model.
- Shahrad et al., [Serverless in the Wild](https://arxiv.org/abs/2003.03423), ATC 2020. The policy §4.2, wasted memory time §5.2.
- Fuerst, Sharma, [FaasCache](https://afuerst.github.io/assets/FaasCache.pdf), ASPLOS 2021. Formula (1) in §4.1, the comparison with HIST §7.1.
- Srinath et al., Feedback Directed Prefetching, HPCA 2007. Accuracy, lateness and pollution in §2.2.
- Patterson et al., [Informed Prefetching and Caching](https://www.pdl.cmu.edu/PDL-FTP/TIP/SOSP15.pdf), SOSP 1995. Benefit against cost in one currency.
- Vellanki, Chervenak, A Cost-Benefit Scheme for High Performance Predictive Prefetching, SC 1999. The same currency with a forecast in place of hints.
- Albers, Garg, Leonardi, Minimizing Stall Time in Single and Parallel Disk Systems, JACM 2000. The problem with the future known.
- Zhang et al., Faster and Cheaper Serverless Computing on Harvested Resources, SOSP 2021. The source of the Azure Functions trace of 2021.
