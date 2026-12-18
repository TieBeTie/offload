# The method of evaluation

Written 2026-12-18, before the runs it describes. What is measured already is said so, the rest is a plan.

## Context

Consider one card with a budget of memory smaller than the models that serve the requests.

$$
\begin{aligned}
&\underbrace{u \in U}_{\text{unit, a block of weights}},\quad \underbrace{b_u}_{\text{its bytes}},\quad \underbrace{t_u}_{\text{its load time}} &&\text{The weights of all models are cut into units.}\\
&\underbrace{\textstyle\sum_{u\ \text{on the card}} b_u + a \le B}_{\text{budget, weights and what is computed}} &&\text{Not all of them fit at once.}\\
&\underbrace{r_1, r_2, \dots}_{\text{requests}},\quad \underbrace{U(r) \subset U}_{\text{units a request uses}} &&\text{A request waits for every unit of its own that is not on the card.}
\end{aligned}
$$

A rule decides at each moment which unit to load and which to unload. The object of the study is the rule. The loader, the
units, the budget and the requests are the same for every rule.

## Question

Does a rule that weighs a predicted use against the price of memory and of the load serve the same requests with less
waiting and less memory held in vain than the rules known for containers, and how far is it from the best schedule?

## Metrics

Two sides of one plan, both in time. A rule that loads everything never waits and wastes memory, a rule that loads
nothing wastes none and always waits. So the two are always shown as a pair.

| Metric | Formula | Name in the literature | Counted now |
| :--- | :--- | :--- | :--- |
| Wait of a request | $W(r)=\sum_{u\in U(r)} \text{wait}(u)$, P50 and P90 over requests | lateness, FDP §2.2.2 | per kind, yes. Over all requests, no |
| Cold share | uses that found their unit not on the card, over all uses | cold start percentage, Serverless in the Wild §5.2 | the count, yes. The share, no |
| Wasted memory time | $\dfrac{\sum_u b_u\,(\text{time on the card}-\text{time in use})}{B\cdot T}$ | normalized wasted memory time, same | `idle_gib_s`, not normalized |
| Accuracy of loads | loads used before they left, over all loads | accuracy, FDP §2.2.1 | yes, `1 - loads_unused_share` |
| Time of a request | wall time by kind, P50 and P90 | latency | P50 by kind, P90 over all |
| Peak memory | the allocator's peak | | yes |

Not counted and not planned for the first paper. Pollution, the uses that waited because a load ahead had pushed
their unit out.

The main figure is the plane of wasted memory time against the wait, one point per rule and budget. The better rule
lies lower and to the left. Serverless in the Wild and FaasCache report the same plane for containers.

## What is compared

| Row | What it is | How it runs here | State |
| :--- | :--- | :--- | :--- |
| All on the card | no manager, the floor of the request time | Diffusers and Transformers as they are | measured |
| Diffusers, three offload modes | what people use today | their code | measured |
| HIST | Serverless in the Wild §4.2. A histogram of idle times per unit, load at the 5th percentile, keep to the 99th, a margin of 10%, a fixed keep time when the histogram is flat | written again here as a rule | not written |
| Greedy-Dual | FaasCache, formula (1). $\text{Priority}=\text{Clock}+\text{Freq}\cdot\text{Cost}/\text{Size}$, the lowest leaves, nothing loads ahead | written again here as a rule | not written |
| predictive-offloading | this library | as it is | measured |
| The best schedule | the lower bound of the wait for a recorded run, all uses known ahead | computed from the trace | a rough figure only |

HIST predicts and does not weigh size or cost. Greedy-Dual weighs size and cost and does not predict. The library does
both, on units smaller than a model. So the two rules are also the ablation of the library.

FaasCache compares itself with HIST the same way, by writing the rule again from its description.

PipeSwitch, DeepPlan, WarmServe and SwapNet are not run. They make a load cheaper or need a cluster, and are named in
the related work.

### The same knowledge for every rule

The benchmark tells one second ahead which kind of request comes. The library learns the delay from that signal to
each unit. HIST as published sees only the idle times of a unit. Both forms are run.

| Form | What the histogram counts |
| :--- | :--- |
| HIST, as published | the time from the last use of the unit to its next use |
| HIST with the signal | the time from the signal to the use of the unit, one histogram per signal |

The second form is the fair one. The first shows what the signal is worth.

### Constants of HIST moved to seconds

The source counts minutes, 240 bins over four hours. Here 240 bins of 50 ms cover 12 s, three times the longest pause.
The fixed keep time for a flat histogram is the same 12 s. One run at one budget repeats HIST with bins of 25 and of
100 ms, to show the choice does not decide the result.

## Requests

Three models share the card. SD-Turbo makes an image, Whisper small reads 10 s of speech, BLIP base writes a caption,
all fp16. 60 requests, the kind uniform at random, pauses uniform from 1.5 to 4 s, the first 12 dropped. The order is
seeded and is the same in every run.

Not measured. A second set of models, a second card, and requests whose order has structure, such as a caption that
follows an image. Until then the result is an example on one laptop.

## One run, one round, five rounds

| Level | What | Why |
| :--- | :--- | :--- |
| Sample | one request | the spread between requests is the subject, so calls are not averaged in windows |
| Run | 60 requests, 48 kept, P50 and P90 | |
| Pair | a run with no history, then a run that begins with what the first learned | the library and HIST both learn from the past |
| Round | every row once, the rows interleaved | the laptop card drifts between sessions, 0.30 to 0.75 s for speech |
| Result | five rounds, the median of the five and the least and the largest | PipeSwitch and DeepPlan report the mean of 100 short runs. A run here takes 3 minutes |

Recorded with each run. The commit, the driver, the budget, the size of a block, whether it began with a history.
The voice assistant that shares the card is off, and the script checks this before each run.

## What counts as a result

Written before the runs.

1. The floor is the distance between the least and the largest of the five rounds of one row.
2. A rule is ahead of another at a budget when its median wait is lower by more than the larger of the two floors and its
   wasted memory time is not higher by more than the floor.
3. A difference inside the floor is written as not told apart.
4. The order of requests is seeded, so request $i$ is the same in every run and two rules are compared in pairs. The 95%
   interval of a difference comes from 10,000 bootstrap resamples of requests. The text says significantly or not
   significant and nothing in between.
5. The constants of the library were chosen on the order with seed 0. The comparison of rules runs on an order with
   another seed that no run has used before, so that the result is not a fit to the requests it is shown on.
6. A row where the library loses stays in the table.

## Order of work

| Step | State |
| :--- | :--- |
| Five rounds of the rows that exist, Diffusers and the library at five budgets | running, 2026-12-18 |
| Wait over all requests, cold share and normalized wasted memory time in the output of the benchmark, a seed for the order | not done |
| HIST and Greedy-Dual as rules, with tests | not done |
| Five rounds of three rules at three budgets on blocks, 1.1, 1.7 and 2.4 GiB | not done |
| The best schedule computed from the traces of those runs | not done |
| The plane of wasted memory time against the wait | not done |

## Sources

- Shahrad et al., [Serverless in the Wild](https://arxiv.org/abs/2003.03423), ATC 2020. The policy §4.2, the plane of cold starts against wasted memory time §5.2.
- Fuerst, Sharma, [FaasCache](https://afuerst.github.io/assets/FaasCache.pdf), ASPLOS 2021. Formula (1) in §4.1, the comparison with HIST §7.1.
- Srinath et al., Feedback Directed Prefetching, HPCA 2007. Accuracy, lateness and pollution in §2.2.
- Patterson et al., [Informed Prefetching and Caching](https://www.pdl.cmu.edu/PDL-FTP/TIP/SOSP15.pdf), SOSP 1995. Benefit against cost in one currency.
- Bai et al., [PipeSwitch](https://www.usenix.org/conference/osdi20/presentation/bai), OSDI 2020. Jeong et al., [DeepPlan](https://jeongseob.github.io/assets/papers/jeong_eurosys23.pdf), EuroSys 2023.
