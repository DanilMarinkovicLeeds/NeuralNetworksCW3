# Where GATs look: Does dynamic attention filter out noise edges?

## The question

A graph attention network (GAT)<sup>1</sup> updates each node of a graph (here, a paper in a citation graph) by taking a weighted average of its own features and those of the nodes it is linked to, its neighbours, with weights computed by the network itself; this is the same idea as self-attention in transformers<sup>4</sup>, where each word takes a weighted average over all the words in a sentence, except that a node only averages over its neighbours. Brody et al.<sup>2</sup> proved that GAT scores each neighbour without looking at the node doing the attending ("static" attention) and found that their fix, GATv2, which scores both ends of each link together ("dynamic" attention), lost less accuracy when random fake links were added to the graph, which they attributed, without testing it, to GATv2 learning to ignore the fake links<sup>2 (§4.2)</sup>.

**As random fake links are added to a citation graph, does GATv2 give less weight than GAT to the fake neighbours these links create, and, if GATv2 loses less accuracy, does that explain why?**

## Utility

Real graphs contain misleading links, such as citation errors or links planted by an attacker, so anyone using graph attention needs to know whether it protects a model from them and why. If GATv2 does learn to ignore fake links, its attention weights could be used to flag suspicious links. If it does not, its robustness comes from something else, and its attention says little about which links matter. For researchers, the answer tests an explanation Brody et al.<sup>2</sup> proposed but never checked and complements Mustafa and Burkholz's<sup>3</sup> finding that GATv2 often fails to switch off neighbours that carry no useful information. For students, it shows that the way an attention score is computed determines what it can learn: In UDL's GAT equation<sup>4</sup> the position of the activation function decides whether a node can prefer neighbours that resemble it.

## Ethics

We will use two established public citation benchmarks, Cora (2,708 papers, 7 topics) and CiteSeer (3,327 papers, 6 topics)<sup>5</sup>, whose features record which words each paper contains and whose labels are research topics, so no personal, identifiable or sensitive data are involved. The fake links are synthetic and added only to our own copies of the data. Compute is modest: each model trains in [WE HAVE TO COMPLETE THIS LATER]. Adding fake links to a graph is related to adversarial attacks on graph neural networks<sup>6</sup>, but ours are random and untargeted and we will build no attacks, so we judge the risk of misuse to be negligible.

## References

1. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. and Bengio, Y. (2018) [Graph attention networks](https://arxiv.org/abs/1710.10903). *ICLR 2018*.
2. Brody, S., Alon, U. and Yahav, E. (2022) [How attentive are graph attention networks?](https://arxiv.org/abs/2105.14491) *ICLR 2022*.
3. Mustafa, N. and Burkholz, R. (2024) [GATE: How to keep out intrusive neighbors](https://arxiv.org/abs/2406.00418). *ICML 2024*, PMLR 235, pp. 36990–37015.
4. Prince, S.J.D. (2023) [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), chs. 12–13. MIT Press.
5. Sen, P., Namata, G., Bilgic, M., Getoor, L., Gallagher, B. and Eliassi-Rad, T. (2008) [Collective classification in network data](https://ojs.aaai.org/index.php/aimagazine/article/view/2157). *AI Magazine*, 29(3).
6. Zügner, D., Akbarnejad, A. and Günnemann, S. (2018) [Adversarial attacks on neural networks for graph data](https://arxiv.org/abs/1805.07984). *KDD 2018*.
