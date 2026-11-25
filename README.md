# Where GATs look: Does dynamic attention filter out noise edges?

## The question

In a graph attention network (GAT)<sup>1</sup>, each node updates its representation as a learned weighted average of its own and its neighbours' features, yet Brody et al.<sup>2</sup> proved that GAT ranks a node's neighbours by a score that depends only on the neighbour, not on the node doing the ranking ("static" attention). Their fix, GATv2, lets the score depend on both ends of an edge ("dynamic" attention) and lost less accuracy than GAT when randomly sampled non-existent edges were added to the graph before training. They hypothesised that dynamic attention "helps the models distinguishing between given data edges ($\mathcal{E}$) and noise edges ($\mathcal{E}'$)", but measured only accuracy<sup>2 (§4.2)</sup>.

**As randomly sampled non-existent edges are added to a citation graph, does GATv2 give less attention than GAT to the spurious neighbours these edges create, and, if GATv2 loses less accuracy than GAT, does that difference in attention account for it?**

## Utility

Real graphs contain spurious links, such as citation errors or edges planted by an adversary, so practitioners need to know whether attention protects a model from them, and how. GATv2 could resist noise edges in two ways: by giving the spurious neighbours less weight than the real ones, as Brody et al.<sup>2</sup> hypothesised, or by relying more on each node's own features and less on all its neighbours. If it does the first, its attention scores could flag suspicious edges for removal; if it does the second, a simpler model with a separate self-term might do as well, and its attention would say little about which links matter. For researchers, injecting the noise ourselves means we know exactly which edges are spurious, so we can test Brody et al.'s explanation directly. It also extends Mustafa and Burkholz<sup>3</sup>, who found that GATv2 often fails to switch off neighbours that carry no useful information, to neighbours that actively mislead. For students, the project shows why UDL's GAT equation (eq. 13.23)<sup>4</sup> cannot let a node favour neighbours that resemble it, and how moving one nonlinearity makes attention dynamic.

## Ethics

We use two established public citation benchmarks, Cora (2,708 nodes, 7 classes) and CiteSeer (3,327 nodes, 6 classes), with their standard splits<sup>5,6</sup>, for transductive node classification, the same kind of task as Brody et al.'s noise experiment<sup>2</sup>. Node features are word-presence vectors and labels are research topics, so no personal, identifiable or sensitive data are involved; the noise edges are synthetic and added only to our own copies. Each model trains in seconds, so the whole study, including hyperparameter tuning and repeated seeds, [TO DO]. Corrupting graph structure is related to adversarial attacks on graph models<sup>7</sup>, but we add only random, untargeted edges and will build no attacks, so we judge the misuse risk negligible. Our conclusions will cover random noise on citation graphs, not deliberately adversarial edges or other kinds of networks.

## References

1. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P. and Bengio, Y. (2018) [Graph attention networks](https://arxiv.org/abs/1710.10903). *ICLR 2018*.
2. Brody, S., Alon, U. and Yahav, E. (2022) [How attentive are graph attention networks?](https://arxiv.org/abs/2105.14491) *ICLR 2022*.
3. Mustafa, N. and Burkholz, R. (2024) [GATE: How to keep out intrusive neighbors](https://arxiv.org/abs/2406.00418). *ICML 2024*, PMLR 235, pp. 36990–37015.
4. Prince, S.J.D. (2023) [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), ch. 13. MIT Press.
5. Sen, P., Namata, G., Bilgic, M., Getoor, L., Gallagher, B. and Eliassi-Rad, T. (2008) [Collective classification in network data](https://ojs.aaai.org/index.php/aimagazine/article/view/2157). *AI Magazine*, 29(3).
6. Yang, Z., Cohen, W.W. and Salakhutdinov, R. (2016) [Revisiting semi-supervised learning with graph embeddings](https://proceedings.mlr.press/v48/yanga16.html). *ICML 2016*.
7. Zügner, D., Akbarnejad, A. and Günnemann, S. (2018) [Adversarial attacks on neural networks for graph data](https://arxiv.org/abs/1805.07984). *KDD 2018*.