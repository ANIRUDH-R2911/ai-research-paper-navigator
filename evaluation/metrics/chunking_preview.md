# Chunking Preview: Attention Is All You Need

- Pages: 15
- Generated chunks: 73
- Previewed chunks: 40

---

## Chunk 0

- Type: `text`
- Page(s): `[1]`
- Section: `Unspecified`
- Element IDs: `['#/texts/1']`
- Characters: 173

```text
Provided proper attribution is provided, Google hereby grants permission to reproduce the tables and figures in this paper solely for use in journalistic or scholarly works.
```

---

## Chunk 1

- Type: `text`
- Page(s): `[1]`
- Section: `Attention Is All You Need`
- Element IDs: `['#/texts/3', '#/texts/4', '#/texts/5']`
- Characters: 393

```text
Ashish Vaswani∗ Google Brain avaswani@google.com Noam Shazeer∗ Google Brain noam@google.com Niki Parmar∗ Google Research nikip@google.com Jakob Uszkoreit∗ Google Research usz@google.com

Llion Jones∗ Google Research llion@google.com Aidan N. Gomez∗ † University of Toronto aidan@cs.toronto.edu Łukasz Kaiser∗ Google Brain lukaszkaiser@google.com

Illia Polosukhin∗ ‡ illia.polosukhin@gmail.com
```

---

## Chunk 2

- Type: `text`
- Page(s): `[1]`
- Section: `Abstract`
- Element IDs: `['#/texts/7']`
- Characters: 973

```text
The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 Englishto-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature
```

---

## Chunk 3

- Type: `text`
- Page(s): `[1]`
- Section: `Abstract`
- Element IDs: `['#/texts/7']`
- Characters: 165

```text
. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.
```

---

## Chunk 4

- Type: `footnote`
- Page(s): `[1]`
- Section: `Abstract`
- Element IDs: `['#/texts/8']`
- Characters: 905

```text
∗Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head attention and the parameter-free position representation and became the other person involved in nearly every detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating our research.
```

---

## Chunk 5

- Type: `footnote`
- Page(s): `[1]`
- Section: `Abstract`
- Element IDs: `['#/texts/9']`
- Characters: 38

```text
†Work performed while at Google Brain.
```

---

## Chunk 6

- Type: `footnote`
- Page(s): `[1]`
- Section: `Abstract`
- Element IDs: `['#/texts/10']`
- Characters: 41

```text
‡Work performed while at Google Research.
```

---

## Chunk 7

- Type: `text`
- Page(s): `[2]`
- Section: `1 Introduction`
- Element IDs: `['#/texts/13']`
- Characters: 416

```text
Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures [38, 24, 15].
```

---

## Chunk 8

- Type: `text`
- Page(s): `[2]`
- Section: `1 Introduction`
- Element IDs: `['#/texts/14']`
- Characters: 755

```text
Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states ht, as a function of the previous hidden state ht-1 and the input for position t. This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks [21] and conditional computation [32], while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.
```

---

## Chunk 9

- Type: `text`
- Page(s): `[2]`
- Section: `1 Introduction`
- Element IDs: `['#/texts/15', '#/texts/16']`
- Characters: 731

```text
Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.
```

---

## Chunk 10

- Type: `text`
- Page(s): `[2]`
- Section: `2 Background`
- Element IDs: `['#/texts/18']`
- Characters: 825

```text
The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12]. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.
```

---

## Chunk 11

- Type: `text`
- Page(s): `[2]`
- Section: `2 Background`
- Element IDs: `['#/texts/19', '#/texts/20', '#/texts/21']`
- Characters: 987

```text
Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22].

End-to-end memory networks are based on a recurrent attention mechanism instead of sequencealigned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks [34].

To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequencealigned RNNs or convolution. In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9].
```

---

## Chunk 12

- Type: `text`
- Page(s): `[2]`
- Section: `3 Model Architecture`
- Element IDs: `['#/texts/23']`
- Characters: 482

```text
Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations (x1, ..., xn) to a sequence of continuous representations z = (z1, ..., zn). Given z, the decoder then generates an output sequence (y1, ..., ym) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.
```

---

## Chunk 13

- Type: `figure`
- Page(s): `[3]`
- Section: `3 Model Architecture`
- Element IDs: `['#/pictures/0']`
- Characters: 65

```text
Figure reference: Figure 1: The Transformer - model architecture.
```

---

## Chunk 14

- Type: `text`
- Page(s): `[3]`
- Section: `3 Model Architecture`
- Element IDs: `['#/texts/26']`
- Characters: 213

```text
The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1, respectively.
```

---

## Chunk 15

- Type: `text`
- Page(s): `[3]`
- Section: `3.1 Encoder and Decoder Stacks`
- Element IDs: `['#/texts/28']`
- Characters: 628

```text
Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm(x + Sublayer(x)), where Sublayer(x) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension dmodel = 512.
```

---

## Chunk 16

- Type: `text`
- Page(s): `[3]`
- Section: `3.1 Encoder and Decoder Stacks`
- Element IDs: `['#/texts/29']`
- Characters: 685

```text
Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position i can depend only on the known outputs at positions less than i.
```

---

## Chunk 17

- Type: `text`
- Page(s): `[3]`
- Section: `3.2 Attention`
- Element IDs: `['#/texts/31']`
- Characters: 200

```text
An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum
```

---

## Chunk 18

- Type: `figure`
- Page(s): `[4]`
- Section: `Scaled Dot-Product Attention`
- Element IDs: `['#/pictures/2']`
- Characters: 151

```text
Figure reference: Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.
```

---

## Chunk 19

- Type: `text`
- Page(s): `[4]`
- Section: `Scaled Dot-Product Attention`
- Element IDs: `['#/texts/36']`
- Characters: 135

```text
of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.
```

---

## Chunk 20

- Type: `text`
- Page(s): `[4]`
- Section: `3.2.1 Scaled Dot-Product Attention`
- Element IDs: `['#/texts/38', '#/texts/39']`
- Characters: 524

```text
We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension dk, and values of dimension dv. We compute the dot products of the query with all keys, divide each by √dk, and apply a softmax function to obtain the weights on the values.

In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix Q. The keys and values are also packed together into matrices K and V . We compute the matrix of outputs as:
```

---

## Chunk 21

- Type: `text`
- Page(s): `[4]`
- Section: `3.2.1 Scaled Dot-Product Attention`
- Element IDs: `['#/texts/41', '#/texts/42']`
- Characters: 928

```text
The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of 1 √dk . Additive attention computes the compatibility function using a feed-forward network with a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

While for small values of dk the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of dk [3]. We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients 4 . To counteract this effect, we scale the dot products by 1 √dk .
```

---

## Chunk 22

- Type: `text`
- Page(s): `[4]`
- Section: `3.2.2 Multi-Head Attention`
- Element IDs: `['#/texts/44']`
- Characters: 525

```text
Instead of performing a single attention function with dmodel-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values h times with different, learned linear projections to dk, dk and dv dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding dv-dimensional output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.
```

---

## Chunk 23

- Type: `footnote`
- Page(s): `[4]`
- Section: `3.2.2 Multi-Head Attention`
- Element IDs: `['#/texts/45']`
- Characters: 220

```text
4 To illustrate why the dot products get large, assume that the components of q and k are independent random variables with mean 0 and variance 1. Then their dot product, q · k = ∑dk i=1 qiki, has mean 0 and variance dk.
```

---

## Chunk 24

- Type: `text`
- Page(s): `[5]`
- Section: `3.2.2 Multi-Head Attention`
- Element IDs: `['#/texts/47']`
- Characters: 189

```text
Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.
```

---

## Chunk 25

- Type: `text`
- Page(s): `[5]`
- Section: `3.2.2 Multi-Head Attention`
- Element IDs: `['#/texts/50', '#/texts/51']`
- Characters: 388

```text
Where the projections are parameter matrices W Q i ∈ Rdmodel×dk , W K i ∈ Rdmodel×dk , W V i ∈ Rdmodel×dv and W O ∈ Rhdv×dmodel .

In this work we employ h = 8 parallel attention layers, or heads. For each of these we use dk = dv = dmodel/h = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.
```

---

## Chunk 26

- Type: `text`
- Page(s): `[5]`
- Section: `3.2.3 Applications of Attention in our Model`
- Element IDs: `['#/texts/53']`
- Characters: 66

```text
The Transformer uses multi-head attention in three different ways:
```

---

## Chunk 27

- Type: `list`
- Page(s): `[5]`
- Section: `3.2.3 Applications of Attention in our Model`
- Element IDs: `['#/texts/54', '#/texts/55']`
- Characters: 652

```text
In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [38, 2, 9].
The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.
```

---

## Chunk 28

- Type: `list`
- Page(s): `[5]`
- Section: `3.2.3 Applications of Attention in our Model`
- Element IDs: `['#/texts/56']`
- Characters: 443

```text
Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to -∞) all values in the input of the softmax which correspond to illegal connections. See Figure 2.
```

---

## Chunk 29

- Type: `text`
- Page(s): `[5]`
- Section: `3.3 Position-wise Feed-Forward Networks`
- Element IDs: `['#/texts/58']`
- Characters: 272

```text
In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.
```

---

## Chunk 30

- Type: `text`
- Page(s): `[5]`
- Section: `3.3 Position-wise Feed-Forward Networks`
- Element IDs: `['#/texts/60']`
- Characters: 305

```text
While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1. The dimensionality of input and output is dmodel = 512, and the inner-layer has dimensionality dff = 2048.
```

---

## Chunk 31

- Type: `text`
- Page(s): `[5]`
- Section: `3.4 Embeddings and Softmax`
- Element IDs: `['#/texts/62']`
- Characters: 496

```text
Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension dmodel. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by √dmodel.
```

---

## Chunk 32

- Type: `table`
- Page(s): `[6]`
- Section: `3.4 Embeddings and Softmax`
- Element IDs: `['#/tables/0']`
- Characters: 928

```text
Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations for different layer types. n is the sequence length, d is the representation dimension, k is the kernel size of convolutions and r the size of the neighborhood in restricted self-attention.

| Layer Type                  | Complexity per Layer   | Sequential Operations   | Maximum Path Length   |
|-----------------------------|------------------------|-------------------------|-----------------------|
| Self-Attention              | O(n2 · d)              | O(1)                    | O(1)                  |
| Recurrent                   | O(n · d2 )             | O(n)                    | O(n)                  |
| Convolutional               | O(k · n · d2 )         | O(1)                    | O(logk(n))            |
| Self-Attention (restricted) | O(r · n · d)           | O(1)                    | O(n/r)                |
```

---

## Chunk 33

- Type: `text`
- Page(s): `[6]`
- Section: `3.5 Positional Encoding`
- Element IDs: `['#/texts/66', '#/texts/67']`
- Characters: 594

```text
Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension dmodel as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

In this work, we use sine and cosine functions of different frequencies:
```

---

## Chunk 34

- Type: `text`
- Page(s): `[6]`
- Section: `3.5 Positional Encoding`
- Element IDs: `['#/texts/69', '#/texts/70']`
- Characters: 719

```text
where pos is the position and i is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2π to 10000 · 2π. We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset k, P Epos+k can be represented as a linear function of P Epos.

We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.
```

---

## Chunk 35

- Type: `text`
- Page(s): `[6]`
- Section: `4 Why Self-Attention`
- Element IDs: `['#/texts/72', '#/texts/73']`
- Characters: 605

```text
In this section we compare various aspects of self-attention layers to the recurrent and convolutional layers commonly used for mapping one variable-length sequence of symbol representations (x1, ..., xn) to another sequence of equal length (z1, ..., zn), with xi, zi ∈ Rd , such as a hidden layer in a typical sequence transduction encoder or decoder. Motivating our use of self-attention we consider three desiderata.

One is the total computational complexity per layer. Another is the amount of computation that can be parallelized, as measured by the minimum number of sequential operations required.
```

---

## Chunk 36

- Type: `text`
- Page(s): `[6]`
- Section: `4 Why Self-Attention`
- Element IDs: `['#/texts/74']`
- Characters: 610

```text
The third is the path length between long-range dependencies in the network. Learning long-range dependencies is a key challenge in many sequence transduction tasks. One key factor affecting the ability to learn such dependencies is the length of the paths forward and backward signals have to traverse in the network. The shorter these paths between any combination of positions in the input and output sequences, the easier it is to learn long-range dependencies [12]. Hence we also compare the maximum path length between any two input and output positions in networks composed of the different layer types.
```

---

## Chunk 37

- Type: `text`
- Page(s): `[6]`
- Section: `4 Why Self-Attention`
- Element IDs: `['#/texts/75']`
- Characters: 882

```text
As noted in Table 1, a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations. In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations. To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size r in the input sequence centered around the respective output position. This would increase the maximum path length to O(n/r). We plan to investigate this approach further in future work.
```

---

## Chunk 38

- Type: `text`
- Page(s): `[7]`
- Section: `4 Why Self-Attention`
- Element IDs: `['#/texts/77']`
- Characters: 730

```text
A single convolutional layer with kernel width k < n does not connect all pairs of input and output positions. Doing so requires a stack of O(n/k) convolutional layers in the case of contiguous kernels, or O(logk(n)) in the case of dilated convolutions [18], increasing the length of the longest paths between any two positions in the network. Convolutional layers are generally more expensive than recurrent layers, by a factor of k. Separable convolutions [6], however, decrease the complexity considerably, to O(k · n · d + n · d2 ). Even with k = n, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model.
```

---

## Chunk 39

- Type: `text`
- Page(s): `[7]`
- Section: `4 Why Self-Attention`
- Element IDs: `['#/texts/78']`
- Characters: 350

```text
As side benefit, self-attention could yield more interpretable models. We inspect attention distributions from our models and present and discuss examples in the appendix. Not only do individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences.
```

---

*Preview truncated. 33 additional chunks were not displayed.*
