# Where GATs look: Does dynamic attention filter out noise edges?

## The question

A graph attention network (GAT)<sup>1</sup> updates each node of a graph (here, a product in a co-purchase graph) by taking a weighted average of its own features and those of the nodes it is linked to, its neighbours, with weights computed by the network itself; this is the same idea as self-attention in transformers<sup>4</sup>, where each word takes a weighted average over all the words in a sentence, except that a node only averages over its neighbours. Brody et al.<sup>2</sup> proved that GAT ranks neighbours independently of the node doing the attending ("static" attention) and found that their fix, GATv2, which scores both ends of each link together ("dynamic" attention), lost less accuracy when random fake links were added to the graph, which they attributed, without testing it, to GATv2 learning to ignore the fake links<sup>2 (§4.2)</sup>.

**As random fake links are added to a co-purchase graph, does GATv2 give less weight than GAT to the fake neighbours these links create, and, if GATv2 loses less accuracy, does that explain why?**

## Utility

Real graphs contain misleading links, such as citation errors or links planted by an attacker, so anyone using graph attention needs to know whether it protects a model from them and why. If GATv2 does learn to ignore fake links, its attention weights could be used to flag suspicious links. If it does not, that would weaken this explanation of its robustness and the case for using its attention weights this way. For researchers, the answer tests an explanation Brody et al.<sup>2</sup> proposed but never checked and complements Mustafa and Burkholz's<sup>3</sup> finding that GATv2 often fails to switch off neighbours that carry no useful information. For students, it shows that the way an attention score is computed determines what it can learn: In UDL's GAT equation<sup>4</sup> the position of the activation function changes how neighbour rankings can depend on the node doing the attending.

## Ethics

We will use two established public co-purchase benchmarks, Amazon Photo (7,650 products, 8 categories) and Amazon Computers (13,752 products, 10 categories)<sup>5</sup>, whose features record which words appear in each product's reviews and whose labels are product categories, so no personal, identifiable or sensitive data are involved. The fake links are synthetic and added only to our own copies of the data. Based on our measured runtimes and published graph-training benchmarks<sup>7</sup>, we estimate that each experimental condition takes around 30 minutes on a single GeForce RTX 5070, the GPU in the lab machines in the William Bragg Building, including hyperparameter tuning and all seed repetitions. This is a rough extrapolation rather than a measurement on that card; early stopping and cached results limit repeated computation. Adding fake links to a graph is related to adversarial attacks on graph neural networks<sup>6</sup>, but ours are random and untargeted and we will build no attacks, so we judge the risk of misuse to be negligible.

## References

1. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. and Bengio, Y. (2018) [Graph attention networks](https://arxiv.org/abs/1710.10903). *ICLR 2018*.
2. Brody, S., Alon, U. and Yahav, E. (2022) [How attentive are graph attention networks?](https://arxiv.org/abs/2105.14491) *ICLR 2022*.
3. Mustafa, N. and Burkholz, R. (2024) [GATE: How to keep out intrusive neighbors](https://arxiv.org/abs/2406.00418). *ICML 2024*, PMLR 235, pp. 36990–37015.
4. Prince, S.J.D. (2023) [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), chs. 12–13. MIT Press.
5. Shchur, O., Mumme, M., Bojchevski, A. and Günnemann, S. (2018) [Pitfalls of graph neural network evaluation](https://arxiv.org/abs/1811.05868). *Relational Representation Learning Workshop, NeurIPS 2018*.
6. Zügner, D., Akbarnejad, A. and Günnemann, S. (2018) [Adversarial attacks on neural networks for graph data](https://arxiv.org/abs/1805.07984). *KDD 2018*.
7. TechnoLynx (2026) *LynxBenchAI 26Q3*: GraphGPS FP32 training results for the [RTX 5070](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-geforce-rtx-5070/), [L40S](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-l40s/) and [A100 80GB PCIe](https://www.technolynx.com/lynxbench-ai/gpu/nvidia-a100-80gb-pcie/).
