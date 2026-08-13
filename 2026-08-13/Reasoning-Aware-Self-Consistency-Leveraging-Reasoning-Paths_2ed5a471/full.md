# Reasoning Aware Self-Consistency: Leveraging Reasoning Paths for Efficient LLM Sampling

Guangya Wan<sup>1</sup>\*, Yuqi Wu<sup>2</sup>\*, Jie Chen<sup>2,</sup>†, Sheng Li<sup>1,†</sup>

<sup>1</sup>School of Data Science, University of Virginia

<sup>2</sup>Department of Electrical and Computer Engineering, University of Alberta {wxr9et,shengli}@virginia.edu, {yuqi14,jc65}@ualberta.ca

## Abstract

Self-Consistency mitigates hallucinations in Large Language Models (LLMs) by sampling multiple reasoning paths, but it lacks a systematic approach to determine the optimal number of samples or select the most faithful rationale. To address this limitation, we introduce Reasoning-Aware Self-Consistency (RASC), a novel framework that enhances sampling efficiency and reasoning faithfulness by dynamically evaluating both outputs and rationales. RASC assesses the quality of reasoning and the consistency of answers for each generated sample, using these assessments to guide early stopping decisions and rationale selection.The framework employs criteria-based stopping and weighted majority voting, enabling more informed choices on when to halt sampling and which rationale to select. Our comprehensive experiments across diverse question-answering datasets demonstrate that RASC outperforms existing methods, reducing sample usage by approximately 70% while maintaining accuracy. Moreover, RASC facilitates the selection of high-fidelity rationales, thereby improving the faithfulness of LLM outputs. Our approach effectively addresses the efficiency-accuracy trade-off in LLM reasoning tasks, offering a new perspective for more nuanced, faithful, and effective utilization of LLMs in resourceconstrained environments. <sup>1</sup>

## 1 Introduction

Large Language Models (LLMs) have demonstrated remarkable complex reasoning capabilities in various domains (Wan et al., 2024b; Ahn et al., 2024a), particularly when employing chainof-thought (CoT) prompting (Wei et al., 2022) which allows LLMs to generate reasoning paths (RPs) before answers. Building upon this, Wang et al. (2023) introduced Self-Consistency (SC), a decoding strategy that significantly enhances reasoning performance by sampling multiple RPs and marginalizing over these samples. This approach has substantially improved LLM’s performance across various reasoning domains (Tan et al., 2023; Ahn et al., 2024b). However, SC’s effectiveness is tied to the number of reasoning paths sampled, creating a critical trade-off between performance and computational cost. While the original paper show that sampling more paths (e.g., 40) generally leads to better performance, there’s no systematic method to determine the optimal number of samples for any given task. This ambiguity often results in over-sampling, leading to excessive computational demands (Li et al., 2024b). Thus, we need more efficient methods that can maintain SC’s reasoning benefits while reducing its computational burden.

Recent research has introduced early-stopping mechanisms to address the computational costs of Self-Consistency. Adaptive Consistency (AC) (Aggarwal et al., 2023) employs incremental sampling, terminating when a clear majority emerges based on a predefined probability distribution, while Early Stopping Self-Consistency (ESC) (Li et al., 2024b) segments the preset sample size into windows and stops sampling when answers within a window achieve uniformity. Although these methods effectively reduce computational demands, they fail to address two critical limitations in the original self-consistency approach: (1) they treat all samples equally for sampling decisions, basing the stopping criteria solely on the consistency of final answers, with this uniform treatment extending to the use of majority voting; (2) these approaches lack of a formal mechanism to distinguish and prioritize the most faithful and high-quality rationale among the selected samples, which can be critical in domains that require precise explanations such as healthcare and science (Wang et al., 2024a; Lu et al., 2022; Wu et al., 2024).

![](images/a56fba5d093f8bb570cd28b7c98354fd3cec0651793c55ace633dcd458696913.jpg)  
Figure 1: Comparison between Self Consistency and Reasoning-Aware Self Consistency (RASC) methods for a reasoning problem. The top half illustrates the standard Self Consistency approach, generating multiple reasoning paths and using majority voting for the final answer. The bottom half demonstrates RASC’s improvements: it assigns scores based on the qualities of both answers and reasoning paths, effectively handling incorrect or irrelevant responses. RASC’s resampling and stop condition mechanisms optimize sampling, enhancing efficiency and maintaining accuracy. Moreover, RASC enables the selection of the most faithful rationale among generated samples, improving the quality and reliability of the reasoning process in complex tasks

To address these limitations while preserving the benefits of self-consistency, we propose Reasoning-Aware Self-Consistency (RASC), a framework that enhances the original SC approach. As illustrated in Fig. 1, our method assesses both the rationales across samples and the consistency of final answers, which enables more nuanced and efficient sampling. RASC is motivated by the principle that higher-quality rationale often leads to better LLM reasoning (Zelikman et al., 2022). By leveraging this insight, RASC prioritizes robust reasoning in decision-making and enables early stopping when a consistent pattern of high-quality RP and consistency of answers is observed. This approach not only improves efficiency but also allows RASC to identify the most faithful and high-quality chains of thought among selected samples. Our approach significantly outperforms existing methods across 10 datasets spanning Commonsense, Mathematical, and Symbolic reasoning, reducing sample usage by 60%-80% while maintaining or improving accuracy. Furthermore, experiments demonstrate RASC’s ability to select high-fidelity chain-of-thought reasoning, as well as its robustness across various datasets, prompting strategies, and multiple base LLM models, highlighting its adaptability to different efficiency-accuracy tradeoffs and application needs. This combination of efficient sampling, high-fidelity reasoning selection, and broad applicability positions RASC as a versatile and powerful tool for enhancing the reasoning capabilities of large language models. In summary, our key contributions are as follows:

• Analysis of Sampling-Based LLM Reasoning Techniques: We present the first systematic evaluation of current SC-based sampling methods for LLM reasoning, offering new insights into their limitations, including the disregard for reasoning quality, uniform sample weighting, and the inability to identify the most faithful rationale.

• Reasoning-Aware Self-Consistency (RASC) Framework: We propose a novel framework that accounts for both rationale quality and answer consistency to dynamically select the number of samples and the best rationale for sampling-based LLM reasoning .

• Robust Evaluation: We showed RASC outperforms existing techniques in efficiency and explanation quality across various settings.

## 2 Related Work

## 2.1 Self-Consistency and Sampling Methods

Self-Consistency (SC) (Wang et al., 2023) is a powerful decoding strategy that mitigates LLM hallucinations by sampling multiple reasoning paths and deriving final answers through majority voting. Recent studies have demonstrated SC’s critical importance and versatility across different domains: Huang et al. (2024) showed that SC outperforms alternative approaches like multi-agent debate for reasoning tasks, while Chen et al. (2024) and Wang et al. (2024b) successfully extended SC to open-ended generation tasks including reasoning domains and text summarization. However, despite its effectiveness, SC incurs significant computational costs at inference time due to its requirement for multiple sampling iterations. To address this limitation, researchers have proposed several adaptive approaches: Adaptive Consistency (AC) (Aggarwal et al., 2023) employs incremental sampling with a Dirichlet-based stopping criterion, while Early-Stopping Self-Consistency (ESC) (Li et al., 2024b) segments sampling into sequential windows and stops when answers achieve uniformity. Although these methods effectively reduce computational demands, they primarily focus on checking the consistency of answers but overlook sample quality variations and the reasoning process’s importance. Our work extends these approaches by addressing such limitations, aiming to enhance both the computational efficiency and faithfulness of self-consistency techniques.

## 2.2 Chain-of-Thought Prompting and Reasoning Process

Chain-of-Thought (CoT) prompting (Wei et al., 2022) has significantly enhanced LLM performance through step-by-step reasoning, with variants (Kojima et al., 2022; Zhou et al., 2023) further refining this approach. Recent work has sparked the idea that higher-quality intermediate reasoning paths lead to better final answers (Zelikman et al., 2022; Zhang et al., 2024a; Khan et al., 2024), concerns about the faithfulness of CoT-generated explanations have also emerged, particularly the risk of hallucination snowballing (Zhang et al., 2024b). This has prompted a research theme on how to evaluate the intermedaite reasoning paths (Lightman et al., 2024; Radhakrishnan et al., 2023; Golovneva et al., 2023) and developing methods for reasoning path correction for better reasoning (Wan et al., 2024a; Miao et al., 2024; Weng et al., 2023).Building on these advancements, our work introduces RASC, which adapts CoT evaluation frameworks to the self-consistency setting to dynamically enhancing the reliability and faithfulness of SC-based reasoning.

## 3 Reasoning-Aware Self-Consistency

Self-Consistency (SC) and its variants enhance question-answering accuracy in Large Language Models (LLMs) by generating multiple answers, but often overlook reasoning processes, leading to inefficient sampling. We propose Reasoning-Aware Self-Consistency (RASC), a framework that optimizes sampling efficiency while maintaining accuracy by evaluating both reasoning paths and answers. RASC introduces a sufficiency scoring function that combines reasoning quality and answer consistency features, mapped to a continuous score via an optimized classifier. The framework employs a dynamic sampling process with a buffer of high-quality samples, stopping when a predefined capacity is reached. Finally, RASC uses weighted majority voting based on the scores to select the final answer and most faithful reasoning path. This approach integrates reasoning evaluation into the self-consistency process, offering a more faithful and computationally efficient method for complex question-answering tasks in LLMs.

## 3.1 Reasoning and Answer Level Features

We formalize our sufficiency scoring approach by defining a function $F : X \to [ 0 , 1 ]$ , where X represents the space of all possible reasoning-answer pairs. This score is a composite measure of reasoning quality and answer consistency, indicating whether it’s sufficient to terminate sampling. For a given reasoning-answer pair $x = ( r , a ) \in X$ , we approximate $F ( x )$ through a composition of functions: $F ( x ) \approx f _ { \theta ^ { * } } ( \phi ( x ) )$ . Here, $\phi : X \to \mathbb { R } ^ { n }$ is a feature extraction function mapping the reasoninganswer pair to an n-dimensional real-valued vector, and $f _ { \theta ^ { * } } : \mathbb { R } ^ { n }  [ 0 , 1 ]$ is an optimized classifier that outputs a continuous sufficiency score given the n-dimensional input value. To capture both reasoning quality and answer consistency, we design ϕ to extract two sets of features:

Reasoning Quality Features: These features as-

Table 1: Answer-Level and Reasoning-Level Features for RASC. These features were designed based on our preliminary analysis (Appendix A.8) and insights from previous literature (Jin et al., 2024; Li et al., 2024a; Zhang et al., 2023; Huang et al., 2025; Hosking et al., 2024; Bang, 2023; Tu et al., 2020; Golovneva et al., 2023). They capture various aspects of reasoning quality and answer consistency. Symbols in parentheses indicate relationships between samples: \*-Consistency targets exact matches, while -Relevance considers vocabulary overlap. This comprehensive set of features enables RASC to make informed decisions about sampling sufficiency. Refer to Table 20 in appendix for specific examples.
<table><tr><td>Feature</td><td>Description</td><td>Calculation</td></tr><tr><td>Answer-Level Features</td><td></td><td></td></tr><tr><td>Local-Consistency  $( a _ { t }  a _ { t - 1 } )$ </td><td>Check if the current answer is the same as the prior answer.</td><td> $L C = 1 { \mathrm { i f } } a _ { t } = a _ { t - 1 } ,$  otherwise  $L C = 0$   $G C = 1 { \mathrm { i f } } a _ { t } \in A ,$ </td></tr><tr><td>Global-Consistency  $( a _ { t }  a _ { 1 } , . . . , a _ { t - 1 } )$ </td><td>Check if the current answer is within the previous answers.</td><td>otherwise  $G C = 0$   $P E = 1$  if the answer is</td></tr><tr><td>Parsing-Error (at)</td><td>Ans: error → Parsing-Error = 1; Ans: 2 → Parsing-Error = 0</td><td>an error, otherwise  $P E = 0$ </td></tr><tr><td>Reasoning-Level Features</td><td></td><td></td></tr><tr><td>RP-Length Num-of-Steps (rt)</td><td>Reasoning path string length.</td><td>RP-Length = len(RP) Num-of-Steps =</td></tr><tr><td>Step-Relevance (rt)</td><td>Number of steps in reasoning paths.</td><td>count(steps)</td></tr><tr><td></td><td>The coherence between the reasoning steps (number of overlapping words).</td><td> $\begin{array} { r } { S R = \frac { | A \cap B | } { | A \cup B | } } \end{array}$  where  $A = { \mathrm { v o c a b i n ~ s t e p } } _ { t - 1 } ,$   $B = { \mathrm { v o c a b i n ~ s t e p } } _ { t }$ </td></tr><tr><td>Question-Relevance  $( r _ { t }  Q )$ </td><td>The similarity between the input question  $Q$  and the reasoning path.</td><td> $\begin{array} { r } { Q R = \frac { | A \cap B | } { | A \cup B | } } \end{array}$  where  $A =$  vocab in question,</td></tr><tr><td>Error-Admitting (rt)</td><td>The LLM acknowledges making mistakes during the response.</td><td>B = vocab in RP  $E A = 1$  if ERROR else</td></tr><tr><td>Local-Relevance  $( r _ { t }  r _ { t - 1 } )$ </td><td>The similarity between the current and previous generated</td><td> $E A = 0$   $\begin{array} { r } { L R = \frac { | A \cap B | } { | A \cup B | } } \end{array}$  where</td></tr><tr><td>Global-Relevance</td><td>reasoning paths.</td><td> $A = { \mathrm { v o c a b i n ~ } } R P _ { t - 1 } ,$   $B = { \mathrm { v o c a b i n ~ } } R P _ { t }$ </td></tr><tr><td> $( r _ { t }  r _ { 1 } , . . . , r _ { t - 1 } )$ </td><td>The similarity between the concatenation of all previous sample RPs and the current sample RP. B = vocab in</td><td> $\begin{array} { r } { G R = \frac { | A \cap B | } { | A \cup B | } } \end{array}$  where  $A =$  vocab in  $R P _ { 1 - t - 1 } ,$   $R P _ { t }$ </td></tr></table>

The feature extraction function $\phi$ now combines both Reasoning Quality and Answer Consistency features into a single vector: $\phi ( x _ { i } ) =$ [Local Consistency(x<sub>i</sub>), ..., Global Relevance $\left( x _ { i } \right) ]$ Feature Set Applicability and Extensibility: Our feature set provides a strong foundation for evaluating reasoning quality and answer consistency. We designed $\phi$ with a modular architecture to allow future integration of additional features sess the quality of the RPs generated through CoT prompting. As shown in Table 1, these include measures such as RP-Length, Num-of-Steps, Step-Relevance, and Question-Relevance. These features capture the coherence, relevance, and depth of the reasoning process. In this study, the relevance was calculated as Jaccard Similarity.

Answer Consistency Features: These features, including Local-Consistency and Global-Consistency as shown in Table 1, evaluate the consistency of answers in the generated samples.

as our understanding evolves. Importantly, these features are intentionally lightweight, avoiding computationally intensive extractors to optimize the cost of SC while maintaining effectiveness.

## 3.2 Sampling and Decision Process

Sufficiency Score Computation: We learn a scoring function $f : \mathbb { R } ^ { n }  [ 0 , 1 ]$ from a family of parameterized functions $\mathcal { F }$ , where each function is denoted as $f _ { \theta }$ for parameters $\theta .$ Given a dataset $\textit { \textbf { D } } = \ ( x _ { i } , y _ { i } ) _ { i = 1 } ^ { M }$ , where $x _ { i } ~ = ~ \phi ( r _ { i } , a _ { i } )$ is the feature vector of the i-th reasoning-answer pair $( r _ { i } , a _ { i } )$ , and $y _ { i } \in 0 , 1$ indicates the correctness of the answer, we obtain the optimal parameters $\theta ^ { * }$ by minimizing:

$$
\theta ^ { * } = \arg \operatorname* { m i n } _ { \theta } \left( \frac { 1 } { M } \sum _ { i = 1 } ^ { M } \mathcal { L } ( f _ { \theta } ( x _ { i } ) , y _ { i } ) \right)\tag{1}
$$

Where $\mathcal { L }$ represents the loss function (e.g., crossentropy).

![](images/3b56e55700946d7d48e95d76bf629371eb2812faad7e95effa065471e1874ff8.jpg)  
Figure 2: Reasoning-Aware quality features. Different colour corresponds to different feature visualizations. Ans: Output Answer. The upper dashed box is the reasoning-level features, and the lower dashed box is the answer-level features. The blue and purple arrows represent relative relations between different samples (consistency and relevance).

Stop Condition: For a sequence of K sampled reasoning-answer pairs $x _ { i _ { i = 1 } } ^ { \bar { K } }$ , we compute sufficiency scores $S S _ { i } = f _ { \theta } ( \phi ( x _ { i } ) )$ using the optimized function $f _ { \theta }$ . We maintain a buffer of high-quality pairs with sufficiency scores above a predefined threshold T:

$$
B = ( r _ { i } , a _ { i } ) \mid S S _ { i } \geq T\tag{2}
$$

The sampling process terminates when $| B | \ge N$ where N is a predefined capacity.

Key Trade-off Parameters: N and T are crucial for balancing sample reduction and accuracy. N determines the number of high-quality samples required before stopping, while T sets the threshold for considering a sample as high-quality. Adjusting these parameters allows RASC to prioritize either greater sample reduction or higher accuracy.

Weighted Sampling for Answer and Rationale: Upon reaching the stop condition, RASC determines the final answer and reasoning path through weighted majority voting using the sufficiency scores of pairs in :

$$
\left( \mathrm { A n s } , \mathrm { R P } \right) = \left( \underset { a \in \cal A } { \mathrm { a r g m a x } } \left( \sum _ { ( r _ { i } , a _ { i } ) \in \cal B , a _ { i } = a } S S _ { i } \right) \right.\tag{3}
$$

where  represents the set of possible answers, is the buffer of high-quality reasoning-answer pairs, and $S S _ { i }$ is the sufficiency score for the ith pair. This approach ensures that higher-quality reasoning-answer pairs have greater influence on the final decision. The answer (Ans) with the highest weighted sum of sufficiency scores is selected, and then the most faithful reasoning path (RP) is chosen as the one with the highest sufficiency score among those supporting the selected answer. For complete details, refer to Algorithm 1 and $\mathsf { A p - }$ pendix C for theoretical justification.

Algorithm 1 RASC Early Stopping   
1: Input: Query Q, Threshold T, Buffer Size $N _ { ☉ }$   
Scoring Function F, Base LLM   
2: Output: Final Answer $A _ { b e s t }$ , Best Reasoning   
Apth $R P _ { b e s t }$   
3: $B  \{ \}$ ## Initialize empty buffer   
4: while $| B | < N$ do   
5: $( A _ { i } , R P _ { i } )  \mathcal { M } ( Q )$   
6: $S S _ { i } \gets F ( A _ { i } , R P _ { i } )$   
7: if $S S _ { i } \geq T$ then   
8: $B  B \cup \{ ( A _ { i } , R P _ { i } , S S _ { i } ) \}$   
9: end if   
10: end while   
11: $\mathcal { A }  \{ A | ( A , R P , S S ) \in B \}$   
12: $A _ { b e s t }  \underset { A  A } { \arg \operatorname* { m a x } } \sum _ { ( A ^ { \prime } , R P , S S ) \in B : A ^ { \prime } = A } S S$   
13: $R P _ { b e s t }  \mathrm { a r g } \mathrm { m a x } \{ S S | ( A _ { b e s t } , R P , S S ) \in $   
RP   
<sup>B</sup>}   
14: return $A _ { b e s t } , R P _ { b e s t }$

## 4 Experiments

## 4.1 Experimetnal Setup

Baseline and Data: We compare RASC against three established baseline methods: SC (Wang et al., 2023), AC (Aggarwal et al., 2023), and ESC (Li et al., 2024b). Following the previous work, our main evaluation dataset comprises 16,725 samples spanning commonsense reasoning (Date Understanding, CommonsenseQA), symbolic reasoning (boolean expressions, disambiguation, last letters), and mathematical reasoning (GSM8K, AS-DIV, MathQA, SVAMP). To assess generalizability on unseen data, we use out-of-distribution datasets including BigBench (bench authors, 2023) and StrategyQA (Geva et al., 2021), comprising an additional 10,824 examples that require implicit reasoning steps across various topics. See the $\mathsf { A p - }$ pendix for the configurations of the baseline methods (A.4) and the data (A.6).

Table 2: Performance of Different Reasoning Methods on Mathematical, Commonsense, and Symbolic Reasoning Benchmarks, including Chain-of-Thought (CoT), Self-Consistency (SC), Early-Stopping Self-Consistency (ESC), Adaptive Consistency (AC), and Reasoning-Aware Self-Consistency (RASC). Metrics include Number of Samples Generated ( # of Gen), Accuracy (Acc), and Gained Accuracy per Sample relative to CoT.
<table><tr><td rowspan="2">Model</td><td rowspan="2">Method</td><td colspan="9">Benchmark Category</td></tr><tr><td colspan="3">Mathematical Reasoning</td><td colspan="3">Commonsense Reasoning</td><td colspan="3">Symbolic Reasoning</td></tr><tr><td rowspan="5">GPT-4</td><td>CoT</td><td># of Gen</td><td>Acc</td><td>Gain/Sample</td><td># of Gen</td><td>Acc</td><td>Gain/Sample</td><td># of Gen</td><td>Acc</td><td>Gain/Sample</td></tr><tr><td>SC</td><td>1 40</td><td>82.1% 87.5%</td><td>0.139%</td><td>1 40</td><td>83.2% 88.0%</td><td>0.123%</td><td>1 40</td><td>92.5% 97.3%</td><td>0.123%</td></tr><tr><td>ESC</td><td>6.86 (-82.9%)</td><td>87.3%</td><td>0.889%</td><td>7.93 (-80.2%)</td><td>88.5%</td><td>0.767%</td><td>5.54 (-86.2%)</td><td>97.3%</td><td>1.056%</td></tr><tr><td>AC</td><td>5.89 (-85.3%)</td><td>87.3%</td><td>1.065%</td><td>6.15 (-84.6%)</td><td>87.2%</td><td>0.779%</td><td>4.43 (-88.9%)</td><td>97.3%</td><td></td></tr><tr><td>RASC</td><td>4.59 (-88.5%)</td><td>87.5%</td><td>1.503%</td><td>4.74 (-88.1%)</td><td>88.3%</td><td>1.367%</td><td>4.19 (-89.5%)</td><td>97.3%</td><td>1.395% 1.500%</td></tr><tr><td rowspan="5">GPT-3.5 Turbo</td><td>CoT</td><td>1</td><td>63.5%</td><td></td><td>1</td><td>71.2%</td><td></td><td>1</td><td>80.1%</td><td></td></tr><tr><td>SC</td><td>40</td><td>69.1%</td><td>0.144%</td><td>40</td><td>76.1%</td><td>0.126%</td><td>40</td><td>85.3%</td><td>0.134%</td></tr><tr><td>ESC</td><td>14.94 (-62.7%)</td><td>69.3%</td><td>0.417%</td><td>10.86 (-72.9%)</td><td>76.4%</td><td>0.527%</td><td>7.55 (-81.1%)</td><td>86.0%</td><td>0.903%</td></tr><tr><td>AC</td><td>12.49 (-68.8%)</td><td>67.6%</td><td>0.357%</td><td>8.34 (-79.2%)</td><td>75.0%</td><td>0.517%</td><td>6.39 (-84.0%)</td><td>84.7%</td><td>0.853%</td></tr><tr><td>RASC</td><td>6.62 (-83.5%)</td><td>69.4%</td><td>1.054%</td><td>4.95 (-87.6%)</td><td>76.1%</td><td>1.238%</td><td>4.36 (-89.1%)</td><td>85.3%</td><td>1.547%</td></tr><tr><td rowspan="5">Vicuna-13B</td><td>CoT</td><td>1</td><td>36.2%</td><td></td><td>1</td><td>50.1%</td><td></td><td>1</td><td>41.5%</td><td></td></tr><tr><td>SC</td><td>40</td><td>41.7%</td><td>0.141%</td><td>40</td><td>55.9%</td><td>0.149%</td><td>40</td><td>47.3%</td><td>0.149%</td></tr><tr><td>ESC</td><td>20.29 (-49.3%)</td><td>40.5%</td><td>0.223%</td><td>20.89 (-47.8%)</td><td>50.5%</td><td>0.020%</td><td>23.05 (-42.4%)</td><td>44.0%</td><td>0.113%</td></tr><tr><td>AC</td><td>17.44 (-56.4%)</td><td>42.3%</td><td>0.371%</td><td>19.92 (-50.2%)</td><td>55.9%</td><td>0.306%</td><td>25.77 (-35.6%)</td><td>49.3%</td><td>0.314%</td></tr><tr><td>RASC</td><td>8.24 (-79.4%)</td><td>42.0%</td><td>0.801%</td><td>7.83 (-80.4%)</td><td>55.0%</td><td>0.718%</td><td>8.71 (-78.2%)</td><td>45.3%</td><td>0.494%</td></tr><tr><td rowspan="5">Llama2-7B</td><td>CoT</td><td>1</td><td>18.5%</td><td></td><td>1</td><td>63.2%</td><td></td><td>1</td><td>19.5%</td><td></td></tr><tr><td>SC</td><td>40</td><td>23.0%</td><td>0.115%</td><td>40</td><td>68.9%</td><td>0.146%</td><td>40</td><td>24.2%</td><td>0.121%</td></tr><tr><td>ESC</td><td>27.25 (-31.9%)</td><td>23.5%</td><td>0.190%</td><td>8.85 (-77.9%)</td><td>68.9%</td><td>0.726%</td><td>31.03 (-22.4%)</td><td>24.8%</td><td>0.177%</td></tr><tr><td>AC</td><td>23.91 (-40.2%)</td><td>21.5%</td><td>0.131%</td><td>7.97 (-80.1%)</td><td>68.3%</td><td>0.735%</td><td>24.62 (-38.5%)</td><td>24.2%</td><td>0.199%</td></tr><tr><td>RASC</td><td>10.71 (-73.2%)</td><td>23.2%</td><td>0.484%</td><td>5.11 (-87.2%)</td><td>68.9%</td><td>1.390%</td><td>13.09 (-67.3%)</td><td>24.8%</td><td>0.439%</td></tr></table>

Implementation Details: Our experiments utilize LLAMA2-7B (Meta, 2024), GPT3.5-turbo/GPT4 (OpenAI, 2024), and Vicuna-13B (Chiang et al., 2023). For parameters of our algorithm, we make buffer size N being 5 with a quality threshold T of 0.5 based on experimental results in Figure 3. We use customized metrics that measure the trade-off between efficiency and accuracy to select the best hyper-parameters. We use Logistic Regression as a lightweight sufficiency scoring model, which shows a comparable correlation with human judgments and efficiency on running time. We keep the parameters learned from training set and apply it on testset to prevent overfitting. LLM inference is applied with a temperature of 0.5. See Appendix A for further details on experimental setup, including computational resources, model configurations, and prompts. Additional results, including analysis of various base models and Pearson correlation of other NLG metrics with human juedgement, can be found in Appendix B.

## 4.2 Main Results

RASC Excels Across Diverse Reasoning Tasks and LLMs: Table 2 showcases RASC’s performance across a wide spectrum of reasoning tasks and base Language Models (LLMs). Our comprehensive analysis reveals that RASC consistently achieves superior sample efficiency while maintaining similar accuracy across mathematical, commonsense, and symbolic reasoning tasks. This superior performance and efficiency are statistically significant across multiple benchmarks and models, as detailed in Appendix B.2. The robustness of performance of RASC is further highlighted by its consistent effectiveness across diverse LLMs, from closed-source models like GPT-3.5 Turbo and GPT-4 to open-source alternatives such as Vicuna-13B and Llama2-7B.

Table 3: Performance and Time Analysis of Methods Using GPT-4. Analysis of other models and costs can be found in Appendix B.3.
<table><tr><td>Method</td><td>Accuracy (%)</td><td>Inference Time (s)</td><td>Non- Inference Time (s)</td><td>Total Time (s)</td></tr><tr><td>SC</td><td>90.9</td><td>398.9</td><td>0.00</td><td>398.9</td></tr><tr><td>ESC</td><td>91.0</td><td>67.8</td><td>0.04</td><td>67.9</td></tr><tr><td>AC</td><td>90.6</td><td>54.9</td><td>0.06</td><td>55.0</td></tr><tr><td>RASC</td><td>91.0</td><td>45.1</td><td>2.05</td><td>47.2</td></tr></table>

Note: Values are averages per question over all data.

RASC Excels in Computational Efficiency: Table 3 empirically highlights RASC’s improvement in computational efficiency over other methods. While SC incurs minimum additional computational overhead, it requires the longest inference time. AC and ESC, on the other hand, introduce relatively small overhead due to their stopping criteria calculations. RASC, although introducing the highest non-inference processing time for feature extraction, substantially reduces the overall inference time, which typically constitutes the largest portion of the total computational cost. Notably, RASC reduces inference time by approximately 80% compared to SC, while maintaining similar accuracy, and outperforming other efficient methods. We thus claim that as long as the non-inference overhead remains relatively smaller than the savings in inference time, RASC will consistently prove more computationally efficient. These gains hold across other evaluated models and is especially significant when inference speed is slower, as demonstrated in Table 14 in the Appendix.

Table 4: Performance comparison of different feature sets across reasoning tasks. Answer-level features include final answer characteristics. Reasoning-level features capture the quality of the reasoning process. Combined Features incorporate both answer-level and reasoning-level features. See Table 1 for more feature details.
<table><tr><td rowspan="2">Feature Set</td><td>Mathematical Reasoning</td><td></td><td>Symbolic Reasoning</td><td>CommonSense Reasoning</td></tr><tr><td># Gen</td><td>Acc (%) # Gen</td><td>Acc (%)</td><td># Gen Acc (%)</td></tr><tr><td>Answer-level only</td><td>10.86 55.5</td><td>7.75</td><td>58.0</td><td>6.65 74.9</td></tr><tr><td>Reasoning-level only Combined Features</td><td>5.50 50.4 8.20 55.8</td><td>4.30 6.28</td><td>55.9 58.1</td><td>3.08 72.4 5.63 75.0</td></tr></table>

Results are averaged across all datasets and models. # Gen: Average number of generated samples. Acc: Accuracy.  
Average RASC Correctness vs Average Number of Gen. Samples for Different T and N Values

![](images/6839f3479935161f15acf87235d89ebb643187364e3af0ab5b6483c2a82bd0e9.jpg)

![](images/4f3bbd628bc345dc30fb35644f0ff0dc4725142247e1f29fd8e14248bb017f5e.jpg)

![](images/9223582473d7599c5deb2e193254d7ac3223a86baf1bdd7357ebda42640f75ab.jpg)

![](images/3482a164c58a01c5eee62a6e26a6474b0fbb8c5396193b34408e40afa64b558b.jpg)

![](images/6c739d1c581be4afc17c37b2c7711d6577ad0d19d1d8ec9478a05183d02f0e50.jpg)

![](images/b4a420d23bac61a3e3aafe300679beade6c924dc486114be143de6e9239ca668.jpg)  
Figure 3: Effects of varying N and T on performance tradeoffs, illustrating how changes in these parameters impact both accuracy (RASC Correctness) and the average number of samples generated.

## 4.3 Analysis

Robust Performance and Tunable Efficiency: Fig. 3 shows RASC’s performance across various threshold (T) and buffer size (N) configurations. RASC demonstrates a unique combination of performance stability and customizable efficiency. Accuracy improves consistently as T increases from 0.1 to 0.5, with the most significant gains between $T ~ = ~ 0 . 1$ and $T ~ = ~ 0 . 3$ . Increasing N from 3 to 7 generally enhances accuracy, albeit with diminishing returns. This stability across hyperparameter values showcases RASC’s robustness. RASC allows preference-based tuning: lower T and N values prioritize efficiency with minimal accuracy loss, ideal for resource-constrained scenarios, while higher values maximize accuracy at increased computational cost. This dual characteristic of robustness and adaptability enables RASC to optimize for specific accuracy or efficiency requirements across various computational environments.

Performance Analysis on Tasks with Varying

Table 5: Performance on MMLU Math Categories (GPT-4)
<table><tr><td rowspan="2">Method</td><td colspan="3">Elementary Mathematics</td><td colspan="3">College Mathematics</td><td colspan="3">Abstract Algebra</td></tr><tr><td>#Gen</td><td>Acc</td><td>Gain/Sample</td><td>#Gen</td><td>Acc</td><td>Gain/Sample</td><td>#Gen</td><td>Acc</td><td>Gain/Sample</td></tr><tr><td>CoT</td><td>1</td><td>95.8</td><td>=</td><td>1</td><td>75.4</td><td></td><td>1</td><td>71.0</td><td>I</td></tr><tr><td>SC</td><td>40</td><td>97.8</td><td>0.051</td><td>40</td><td>84.0</td><td>0.231</td><td>40</td><td>76.0</td><td>0.128</td></tr><tr><td>ESC</td><td>4.23</td><td>97.6</td><td>0.558</td><td>8.93</td><td>83.8</td><td>1.114</td><td>12.45</td><td>75.8</td><td>0.442</td></tr><tr><td rowspan="3">ASC</td><td>(-89.4%)</td><td></td><td></td><td>(-77.7%)</td><td></td><td></td><td>(-68.9%)</td><td></td><td></td></tr><tr><td>3.85</td><td>97.7</td><td>0.669</td><td>7.56</td><td>83.7</td><td>1.323</td><td>10.28</td><td>75.7</td><td>0.510</td></tr><tr><td>(-90.4%)</td><td></td><td></td><td>(-81.1%)</td><td></td><td></td><td>(-74.3%)</td><td></td><td></td></tr><tr><td rowspan="2">RASC</td><td>3.12</td><td>97.7</td><td>0.904</td><td>6.15</td><td>83.9</td><td>1.726</td><td>8.54</td><td>75.9</td><td>0.651</td></tr><tr><td>(-92.2%)</td><td></td><td></td><td>(-84.6%)</td><td></td><td></td><td>(-78.7%)</td><td></td><td></td></tr></table>

Note: Categories arranged in order of increasing difficulty (Elementary → College → Abstract)

Difficulty: To further validate RASC’s effectiveness across different difficulty levels, we conducted experiments using the MMLU benchmark, examining performance on mathematical topics of varying complexity: Elementary Mathematics, College Mathematics, and Abstract Algebra.

The results reveal two key patterns. For harder tasks (Abstract Algebra), RASC requires more samples (8.54 vs 6.15 for College Math) to achieve confident stopping, reflecting the reasoning variations in evaluating complex reasoning and result in better performance gains. However, for easier tasks (Elementary Mathematics), RASC achieves extreme sampling efficiency due to rapid recognition of correct reasoning patterns although with a slight less performance improvement. Notably, while harder tasks require more samples, they still maintain significantly reduced sampling compared to SC , demonstrating RASC’s ability to balance sampling efficiency with task complexity.

Individual Impact of Reasoning-Level and Answer-Level Features: Our comprehensive ablation studies reveal the crucial interplay between reasoning-level and answer-level features across various reasoning tasks. Table 4 demonstrates that integrating both feature types consistently outperforms models using either feature set alone regarding the trade-off between accuracy and number ofsamples generated, validating our hypothesis of their complementary nature. While answer-level features provide a strong baseline, as established in previous work, our novel incorporation of reasoning-level features, providing additional insights form the intermediate reasoning, significantly enhances the model’s capabilities in distinguishing better samples, thus reducing the number of generations needed. This synergistic combination enables a more holistic capture of the reasoning process, highlighting the importance of considering both the reasoning path and the final answer in evaluating and optimizing language model outputs.

Selection of High-Fidelity Chains of Thought: Table 6 demonstrates RASC’s superiority over Self-Consistency (SC) in rationale selection across traditional metrics and manual evaluation, with a 0.7- point increase in Human-Eval Score on a 5-point scale. Qualitative analysis in Appendix also supports this: for a travel distance question (Table 9, Sample 1), RASC provides a clear, correct explanation (human scores: 5) while SC introduces ambiguity (scores: 2). This analysis shows RASC’s superior capability in selecting faithful and highquality Chains of Thought (CoTs), consistently producing more accurate, coherent, and relevant explanations for improved problem-solving.

Table 6: Comparison of RASC and SC on CoT Faithfulness. This evaluation used 200 randomly selected questions from our training set. For RASC, we picked the CoT with the highest sufficiency score, and for SC, we selected a random CoT sample that produced the correct final answer. The evaluation assessed BARTScore, CTC, BLURT, and human-evaluated faithfulness scores. For BARTScore, CTC, and BLURT, we manually created golden CoTs as reference.
<table><tr><td>Metric</td><td>RASC</td><td>SC</td><td>Diff.</td></tr><tr><td>BARTScore (Yuan et al., 2021)</td><td>0.61</td><td>0.39</td><td>+0.22</td></tr><tr><td>CTC (Deng et al., 2021)</td><td>0.55</td><td>0.45</td><td>+0.10</td></tr><tr><td>BLURT (Sellam et al., 2020)</td><td>0.58</td><td>0.42</td><td>+0.16</td></tr><tr><td>Human-Eval Scoreª</td><td>4.7</td><td>4.0</td><td>+0.70</td></tr></table>

<sup>a</sup>On a scale of 1-5. All other scores range 0-1, representing ranked-based scores where 1 indicates better metrics for RASC over SC and 0 means the other way around. See Appendix A.11 for details on human evaluation criteria and golden CoT creation process.

## 4.4 Robustness and Generalizability

Table 7: Impact of Different Prompting Strategies on Performance on 100 Random Question from GSM8K dataset, a subset data from Mathematical Reasoning, with GPT-3.5 Turbo (a/b: a = accuracy (%), b = avg. samples)
<table><tr><td>Method</td><td>Zero-shot</td><td>Few-shot</td><td>Least-to-Most</td></tr><tr><td>SC</td><td>69.0 / 40.0</td><td>75.0 / 40.0</td><td>85.0 / 40.0</td></tr><tr><td>ESC</td><td>67.0 / 9.3</td><td>75.0/ 9.5</td><td>85.0 / 8.8</td></tr><tr><td>AC</td><td>69.0 / 8.8</td><td>74.0 /8.4</td><td>85.0 / 7.0</td></tr><tr><td>RASC</td><td>69.0 / 5.1</td><td>75.0 / 5.3</td><td>85.0 / 5.0</td></tr></table>

RASC is consistent on Different Prompts: To check RASC’s robustness to different input

prompts, we evaluated RASC’s performance using three distinct CoT prompting strategies: zero-shot (Kojima et al., 2022), few-shot (Wei et al., 2022), and least-to-most (Zhou et al., 2023). As Table.7 shows, RASC consistently outperforms other methods across all prompting strategies, demonstrating higher accuracy and lower sample (5 steps on average) requirements. This consistency highlights RASC’s adaptability to various ways of eliciting reasoning from language models.

Cross-Domain Adaptability and Performance Scaling: To evaluate RASC’s generalizability beyond our training distribution for reasoning evaluations, we tested it on two external datasets, including BigBench (bench authors, 2023) and StrategyQA (Geva et al., 2021) comprising 10,824 examples requiring implicit reasoning steps across various topics. Using GPT3.5 turbo as the base model, RASC demonstrated robust performance on these unseen, complex datasets. As illustrated in Figure 6 in Appendix, RASC achieved the highest accuracy while significantly reducing the average number ofsamples generated compared to other methods. Notably, RASC outperformed SC in accuracy (0.581 vs 0.579) while using only 14.5% of the samples (5.8 vs 40.0). It also surpassed both ESC and AC in both accuracy and efficiency. This performance suggests RASC’s resilience across varied data distributions, highlighting its ability to generalize effectively to novel reasoning tasks without compromising accuracy or computational efficiency.

## 5 Conclusion

Through our investigation of sampling-based LLM reasoning, we discovered that the quality of intermediate reasoning paths serves as a crucial early indicator for efficient sampling decisions. Building on this insight, we developed RASC, a framework that strategically incorporates reasoning path evaluation into the sampling process. Our approach not only achieved a 60-80% reduction in required samples while maintaining accuracy. By introducing principled methods for assessing reasoning quality and selecting the most faithful rationale from generated samples, RASC provides a systematic solution to the challenge of balancing computational efficiency with reasoning reliability in LLMs. The framework’s success across diverse reasoning tasks demonstrates that focusing on the quality of intermediate reasoning, rather than just final answers, offers a promising direction for developing more efficient and trustworthy LLM reasoning systems.

## 6 Limitations

While RASC demonstrates significant improvements in efficiency and faithfulness across various reasoning tasks, it is important to acknowledge some limitations and areas for future research:

• Feature Limitations: While RASC significantly reduces LLM calls, its reliance on manually designed features introduces computational overhead and potential limitations. The feature extraction process adds processing time that, although generally outweighed by savings from reduced LLM calls, could impact performance in scenarios requiring rapid responses or when handling large batches of simple queries. Moreover, these hand-crafted features, while empirically effective, may not capture all aspects of high-quality reasoning across different domains. Future work could explore adaptive strategies that dynamically adjust feature computation based on runtime constraints, investigate lightweight feature approximations, and leverage unsupervised or transfer learning approaches to automatically identify more comprehensive reasoning quality features.

• Faithfulness Evaluation: While we have shown improvements in faithfulness of the selected chain of thought reasoning, the evaluation relies on automated metrics and limited human evaluation. A more extensive human evaluation could provide stronger evidence on our work.

## References

Pranjal Aggarwal, Aman Madaan, Yiming Yang, et al. 2023. Let’s sample step by step: Adaptiveconsistency for efficient reasoning and coding with llms. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 12375–12396.

Janice Ahn, Rishu Verma, Renze Lou, Di Liu, Rui Zhang, and Wenpeng Yin. 2024a. Large language models for mathematical reasoning: Progresses and challenges. In Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: Student Research Workshop, pages 225–237, St. Julian’s, Malta. Association for Computational Linguistics.

Janice Ahn, Rishu Verma, Renze Lou, Di Liu, Rui Zhang, and Wenpeng Yin. 2024b. Large language models for mathematical reasoning: Progresses and challenges. In Proceedings of the 18th Conference ofthe European Chapter ofthe Associationfor Computational Linguistics.

Anthropic. 2024. The claude 3 model family: Opus, sonnet, haiku. Available online. Accessed: 2024-06- 01.

Fu Bang. 2023. Gptcache: An open-source semantic cache for llm applications enabling faster answers and cost savings. In Proceedings of the 3rd Workshopfor Natural Language Processing Open Source Software (NLP-OSS 2023), pages 212–218.

BIG bench authors. 2023. Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. Transactions on Machine Learning Research.

Xinyun Chen, Renat Aksitov, Uri Alon, Jie Ren, Kefan Xiao, Pengcheng Yin, Sushant Prakash, Charles Sutton, Xuezhi Wang, and Denny Zhou. 2024. Universal self-consistency for large language models. In ICML 2024 Workshop on In-Context Learning.

Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. 2023. Vicuna: An opensource chatbot impressing gpt-4 with 90%\* chatgpt quality.

Mingkai Deng, Bowen Tan, Zhengzhong Liu, Eric Xing, and Zhiting Hu. 2021. Compression, transduction, and creation: A unified framework for evaluating natural language generation. In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pages 7580–7605, Online and Punta Cana, Dominican Republic. Association for Computational Linguistics.

Mor Geva, Daniel Khashabi, Elad Segal, Tushar Khot, Dan Roth, and Jonathan Berant. 2021. Did aristotle use a laptop? a question answering benchmark with implicit reasoning strategies. Transactions of the Association for Computational Linguistics, 9:346– 361.

Olga Golovneva, Moya Peng Chen, Spencer Poff, Martin Corredor, Luke Zettlemoyer, Maryam Fazel-Zarandi, and Asli Celikyilmaz. 2023. ROSCOE: A suite of metrics for scoring step-by-step reasoning. In The Eleventh International Conference on Learning Representations.

Or Honovich, Roee Aharoni, Jonathan Herzig, Hagai Taitelbaum, Doron Kukliansy, Vered Cohen, Thomas Scialom, Idan Szpektor, Avinatan Hassidim, and Yossi Matias. 2022. TRUE: Re-evaluating factual consistency evaluation. In Proceedings ofthe 2022 Conference of the North American Chapter of the Associationfor Computational Linguistics: Human Language Technologies, pages 3905–3920, Seattle,

United States. Association for Computational Linguistics.

Tom Hosking, Phil Blunsom, and Max Bartolo. 2024. Human feedback is not gold standard. In The Twelfth International Conference on Learning Representations.

Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, and Denny Zhou. 2024. Large language models cannot self-correct reasoning yet. In The Twelfth International Conference on Learning Representations.

Lei Huang, Weijiang Yu, Weitao Ma, Weihong Zhong, Zhangyin Feng, Haotian Wang, Qianglong Chen, Weihua Peng, Xiaocheng Feng, Bing Qin, and Ting Liu. 2025. A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. ACM Trans. Inf. Syst., 43(2).

Mingyu Jin, Qinkai Yu, Dong Shu, Haiyan Zhao, Wenyue Hua, Yanda Meng, Yongfeng Zhang, and Mengnan Du. 2024. The impact of reasoning step length on large language models. In Findings of the Association for Computational Linguistics: ACL 2024, pages 1830–1842, Bangkok, Thailand. Association for Computational Linguistics.

Akbir Khan, John Hughes, Dan Valentine, Laura Ruis, Kshitij Sachan, Ansh Radhakrishnan, Edward Grefenstette, Samuel R. Bowman, and Tim Rocktäschel. 2024. Debating with more persuasive llms leads to more truthful answers. In Proceedings of the International Conference on Machine Learning (ICML).

Takeshi Kojima, Shixiang Shane Gu, Machel Reid, Yutaka Matsuo, and Yusuke Iwasawa. 2022. Large language models are zero-shot reasoners. Advances in neural information processing systems, 35:22199– 22213.

Junlong Li, Fan Zhou, Shichao Sun, Yikai Zhang, Hai Zhao, and Pengfei Liu. 2024a. Dissecting human and LLM preferences. In Proceedings of the 62nd Annual Meeting ofthe Associationfor Computational Linguistics (Volume 1: Long Papers), pages 1790– 1811, Bangkok, Thailand. Association for Computational Linguistics.

Yiwei Li, Peiwen Yuan, Shaoxiong Feng, Boyuan Pan, Xinglin Wang, Bin Sun, Heda Wang, and Kan Li. 2024b. Escape sky-high cost: Early-stopping selfconsistency for multi-step reasoning. In The Twelfth International Conference on Learning Representations.

Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2024. Let’s verify step by step. In The Twelfth International Conference on Learning Representations.

Pan Lu, Swaroop Mishra, Tony Xia, Liang Qiu, Kai-Wei Chang, Song-Chun Zhu, Oyvind Tafjord, Peter Clark, and Ashwin Kalyan. 2022. Learn to explain: Multimodal reasoning via thought chains for science question answering. In Advances in Neural Information Processing Systems.

Meta. 2024. Meetllama3. Blog post. Available: https: //llama.meta.com/llama3/.

Ning Miao, Yee Whye Teh, and Tom Rainforth. 2024. Selfcheck: Using LLMs to zero-shot check their own step-by-step reasoning. In The Twelfth International Conference on Learning Representations.

OpenAI. 2024. Introducing gpt-3.5 turbo. Blog post. Available: https://platform.openai.com/docs/ models/gpt-3-5-turbo.

Ansh Radhakrishnan, Karina Nguyen, Anna Chen, Carol Chen, Carson Denison, Danny Hernandez, Esin Durmus, Evan Hubinger, Jackson Kernion, Kamile Lukoši˙ ut¯ e, Newton Cheng, Nicholas Joseph,˙ Nicholas Schiefer, Oliver Rausch, Sam McCandlish, Sheer El Showk, Tamera Lanham, Tim Maxwell, Venkatesa Chandrasekaran, Zac Hatfield-Dodds, Jared Kaplan, Jan Brauner, Samuel R. Bowman, and Ethan Perez. 2023. Question decomposition improves the faithfulness of model-generated reasoning. Preprint, arXiv:2307.11768.

Thibault Sellam, Dipanjan Das, and Ankur P Parikh. 2020. Bleurt: Learning robust metrics for text generation. In Proceedings ofACL.

Yiming Tan, Dehai Min, Yu Li, Wenbo Li, Nan Hu, Yongrui Chen, and Guilin Qi. 2023. Can chatgpt replace traditional kbqa models? an in-depth analysis of the question answering performance of the gpt llm family. In International Semantic Web Conference, pages 348–367. Springer.

Zhengkai Tu, Wei Yang, Zihang Fu, Yuqing Xie, Luchen Tan, Kun Xiong, Ming Li, and Jimmy Lin. 2020. Approximate nearest neighbor search and lightweight dense vector reranking in multi-stage retrieval architectures. In Proceedings of the 2020 ACM SIGIR on International Conference on Theory ofInformation Retrieval, pages 97–100.

Guangya Wan, Yuqi Wu, Jie Chen, and Sheng Li. 2024a. Cot rerailer: Enhancing the reliability of large language models in complex reasoning tasks through error detection and correction. Preprint, arXiv:2408.13940.

Guangya Wan, Yuqi Wu, Mengxuan Hu, Zhixuan Chu, and Sheng Li. 2024b. Bridging causal discovery and large language models: A comprehensive survey of integrative approaches and future directions. Preprint, arXiv:2402.11068.

Li Wang, Xi Chen, XiangWen Deng, Hao Wen, MingKe You, WeiZhi Liu, Qi Li, and Jian Li. 2024a. Prompt engineering in consistency and reliability with the evidence-based guideline for llms. npj Digital Medicine, 7(1):41.

Xinglin Wang, Yiwei Li, Shaoxiong Feng, Peiwen Yuan, Boyuan Pan, Heda Wang, Yao Hu, and Kan Li. 2024b. Integrate the essence and eliminate the dross: Fine-grained self-consistency for free-form language generation. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 11782–11794.

Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc V Le, Ed H. Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. 2023. Self-consistency improves chain of thought reasoning in language models. In The Eleventh International Conference on Learning Representations.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. 2022. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837.

Yixuan Weng, Minjun Zhu, Fei Xia, Bin Li, Shizhu He, Shengping Liu, Bin Sun, Kang Liu, and Jun Zhao. 2023. Large language models are better reasoners with self-verification. In The 2023 Conference on Empirical Methods in Natural Language Processing.

Yuqi Wu, Kaining Mao, Yanbo Zhang, and Jie Chen. 2024. Callm: Enhancing clinical interview analysis through data augmentation with large language models. IEEE Journal of Biomedical and Health Informatics, 28(12):7531–7542.

Weizhe Yuan, Graham Neubig, and Pengfei Liu. 2021. Bartscore: Evaluating generated text as text generation. In Advances in Neural Information Processing Systems, volume 34, pages 27263–27277. Curran Associates, Inc.

Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah Goodman. 2022. STar: Bootstrapping reasoning with reasoning. In Advances in Neural Information Processing Systems.

Dan Zhang, Sining Zhoubian, Ziniu Hu, Yisong Yue, Yuxiao Dong, and Jie Tang. 2024a. ReST-MCTS\*: LLM self-training via process reward guided tree search. In The Thirty-eighth Annual Conference on Neural Information Processing Systems.

Muru Zhang, Ofir Press, William Merrill, Alisa Liu, and Noah Smith. 2024b. How language model hallucinations can snowball. In Proceedings ofthe 41st International Conference on Machine Learning (ICML), Honolulu, Hawaii. PMLR.

Yue Zhang, Yafu Li, Leyang Cui, Deng Cai, Lemao Liu, Tingchen Fu, Xinting Huang, Enbo Zhao, Yu Zhang, Yulong Chen, et al. 2023. Siren’s song in the ai ocean: a survey on hallucination in large language models. arXiv preprint arXiv:2309.01219.

Denny Zhou, Nathanael Schärli, Le Hou, Jason Wei, Nathan Scales, Xuezhi Wang, Dale Schuurmans, Claire Cui, Olivier Bousquet, Quoc V Le, and Ed H.

Chi. 2023. Least-to-most prompting enables complex reasoning in large language models. In The Eleventh International Conference on Learning Representations.

## A Appendix: Experimental Details

## A.1 Base Models

The language models used in our experiments have varying numbers of parameters:

• LLAMA2-7B: This model has 8 billion parameters (Meta, 2024).

• GPT3.5-turbo: The exact number of parameters for this model is not publicly disclosed by OpenAI (OpenAI, 2024).

• Claude-3-Haiku: The number of parameters for this model is not publicly available from Anthropic (Anthropic, 2024).

• Vicuna-13B: This model has 13 billion parameters (Chiang et al., 2023).

## A.2 Computational Resources and

## Infrastructure

Our experiments were conducted using various models and computing resources. Below, we detail the computational budget for each model and the specifications of our computing infrastructure.

## Computational Budget

• LLAMA2-7B: We consumed approximately 100 GPU hours for generating all the collected data, running the model, generating CoT samples, and processing the results.

• GPT3.5-turbo: Approximately \$500 was spent on API calls to OpenAI, covering all experiments including data generation, CoT samples, and result processing.

• Claude-3-Haiku: The total cost for API calls to Anthropic was approximately \$300.

• Vicuna-13B: We utilized approximately 150 GPU hours for experiments, including experimental running, inference on CoT samples, and data processing.

Computing Infrastructure Our experiments were conducted on a computing infrastructure equipped with the following hardware:

• GPU: NVIDIA GeForce RTX 3070 Ti • CPU: 16 cores 11th Generation Intel Core i7 Processors

• RAM: 64GB DDR4

• Storage: 1TB NVMe SSD

This infrastructure provided the necessary computational power and storage capacity to efficiently run our experiments across various models and datasets.

## A.3 Model Configurations

• Temperature: For all LLM calls, we used a temperature setting of 0.7 to balance creativity and coherence in the generated outputs.

• Max Tokens: The maximum number of tokens for each response was set to 1024 for consistency across models.

• Top-p (nucleus sampling): We used a topp value of 0.95 for all model calls to ensure diverse yet relevant outputs.

## A.4 Algorithm Configurations

• ESC Algorithm: We used a window size of 5 for the Entropy-based Stopping Criteria (ESC) algorithm.

• Adaptive Consistency Algorithm: We used the default settings with stopping\_criteria=BetaStoppingCriteria(0.95) and max\_gens = 40.

## A.5 Used Packages

In this study, several online available Python packages are used to conduct experiments and analysis:

• NLTK: For calculating Jaccard Similarity, Ngram, tokenizer

• statistics: For computing logistic regression

• PyTorch: For using pre-trained LLM

• pandas: For data manipulation

• json: Loading and saving JSON data

• sklearn: For supervised learning models training and evaluation

• adaptive\_consistency: For implementing adaptive consistency algorithm

• Levenshtein: For computing Levenshtein distance

• transformers: For Hugging Face pre-trained model usage

• LangChain: For LLM API usage and answer parser

## A.6 Datasets

To assess the generalizability and robustness of our proposed Reasoning-Aware Self-Consistency (RASC) method, we utilize a diverse range of datasets across multiple reasoning categories. Our evaluation leverages Question Answering datasets spanning three main categories:

Mathematical Reasoning: GSM8K, ASDIV, MathQA, SVAMP

Commonsense Reasoning: Date Understanding, CommonsenseQA

Symbolic Reasoning: Boolean Expressions, Disambiguation, Last Letters

These datasets provide a comprehensive foundation for evaluating our method across various problem domains and task types.

Out-of-Domain (OOD) Data: To rigorously test the adaptability and robustness of our RASC method, we incorporate out-of-domain (OOD) data, specifically StrategyQA (Geva et al., 2021) and BigBench (bench authors, 2023). StrategyQA is a question answering benchmark designed for multi-hop reasoning, featuring:

• 2,780 examples requiring implicit reasoning steps.

• Diverse, short questions covering a wide range of strategies.

• Annotations including reasoning step decomposition and supporting evidence.

• A novel data collection procedure to ensure challenging and diverse questions.

BigBench is a comprehensive benchmark consisting of:

• 204 tasks contributed by 450 authors across 132 institutions.

• Diverse topics including linguistics, math, common-sense reasoning, and social bias.

• Tasks designed to be beyond the capabilities of current language models.

• Evaluations across various model scales and architectures.

By using these datasets, we aim to evaluate RASC’s performance on questions that require complex, multi-step reasoning strategies not explicitly stated in the question. This allows us to verify the performance of our method on unseen data that demands sophisticated reasoning capabilities, providing insights into its real-world applicability and resilience across different computational environments and language model architectures. Using GPT3.5 turbo as the base model, RASC demonstrated robust performance on these unseen, complex datasets, comprising a total of 10,824 examples requiring implicit reasoning steps across various topics.

## A.7 Data Processing

We used a custom data preprocessing pipeline implemented in Python to clean and prepare the input data for our experiments:

• For text normalization, we employed NLTK’s word\_tokenize and WordNetLemmatizer.

• We used the json\_parser module to parse the results and extract quality features from the model outputs.

• Our preprocessing pipeline includes steps for handling missing data, removing duplicates, and standardizing text formats.

For more detailed information on our data processing techniques, please refer to our GitHub repository https://anonymous.4open. science/r/SC\_conf-2D4B/README.md.

## A.8 Common LLM Errors and Feature Selection

## A.8.1 Common LLM Errors

As a crucial part of the solution, a faithful reasoning path is even more important than simply getting the correct answer to the question. Therefore, it is crucial for sampling methods, such as self-consistency, to consider the content quality of the reasoning path itself. To better understand the types of errors that LLM often makes during the response, we utilize common mathematical reasoning and commonsense reasoning datasets to systematically summarize the common errors. We start with the common errors observed by Golovneva et al. (2023) and form an initial set of potential quality features defined in Table 20. After human evaluation and statistical analysis, the most frequent mistakes that a bad reasoning path has include inconsistency with the question, lack of step coherence (lack of a logical flow), calculation mistakes, and hallucinations. In addition, we observe that LLMs are more likely to hallucinate when the generated context gets significantly longer. In addition, we observe that the RP always leads to an incorrect answer when it ’admits’ that a mistake has been made in any of the proposed steps. However, the purpose of this study is not to comprehensively analyzing common mistakes or design automated metrics, we purposely exclude features that require intensive computational cost, such as features that have to be extracted by utilizing external machine learning models (SenteceBert, Transformers, or other neural network-based feature extractors).

## A.8.2 Answer-level Features

These features include measures such as consistency between consecutive answers (Local-Consistency), consistency with the most common previous answer (Global-Consistency), and detection of deviations from expected response formats (Parsing-Error).

## A.8.3 Reasoning-level Features

Our novel contribution lies in introducing reasoning-level features, which capture the intrinsic qualities of each Reasoning Path (RP). These features evaluate various aspects of the RP, such as the length and number of reasoning steps (RP-Length, Num-of-Steps), the logical flow between steps (Step-Relevance), and the relevance to the input (Question-Relevance). We also include time depedent features that compare the current RP with previous ones (Local-Consistency, Global-Consistency) and detect self-acknowledged mistakes or uncertainties (Error-Admitting). Refer to Table 20 for more examples. While similar work like ROSCOE (Golovneva et al., 2023) introduces sets of reasoning-level features, our approach extends this by incorporating time-dependent features that compare the current RP with previous ones, allowing us to evaluate the consistency and progression of reasoning across multiple steps

## A.9 Preliminary Feature Analysis

Table 8 presents the correlation coefficients between each feature and the Correctness variable, along with the p-values from t-tests.

<table><tr><td>Feature</td><td>Correlation</td><td>P-value</td></tr><tr><td>Local-Consistency Global-Consistency</td><td>0.367 0.403</td><td>0.00 0.00</td></tr><tr><td>RP-Length Num-of-Steps</td><td>-0.0861</td><td>0.00</td></tr><tr><td>Step-Relevance</td><td>-0.0476</td><td>0.00</td></tr><tr><td></td><td>-0.0264</td><td>1.25e-169</td></tr><tr><td>Question-Relevance</td><td>-0.0423</td><td>0.00</td></tr><tr><td>Error-Admitting</td><td>-0.0492</td><td>0.00</td></tr><tr><td>Local-Relevance</td><td>0.0530</td><td>0.00</td></tr><tr><td>Global-Relevance</td><td>0.0850</td><td>0.00</td></tr></table>

Table 8: Correlation with Correctness and P-values (3 significant figures)

Global-Consistency (0.403) and Local-Consistency (0.367) show the strongest positive correlations with Correctness, suggesting these similarity measures between the actual solution and generated content are most predictive of correctness. All features show statistically significant differences between correct and incorrect instances (p-values  0). RP-Length, Error-Admitting, Question-Relevance, Num-of-Steps, and Step-Relevance have weak negative correlations, indicating that longer solutions or those with more steps are slightly less likely to be correct. Word clouds of internal mistakes (Figures 4 and 5) reveal that both LLAMA3 and GPT-3.5-TURBO models frequently acknowledge potential errors and limitations, using phrases like "There seemed to be a mistake" and "Not enough information". These findings suggest that improving the model’s ability to generate solutions similar to the actual solution and encouraging concise responses could enhance performance, while the models’ self-awareness of mistakes could be leveraged to improve reliability.

## A.10 Sample Generation Prompts

In this study, we explore three different prompting strategies: Chain of Thought (CoT), Few-Shot, and Least-to-Most. Each strategy aims to enhance the performance of Large Language Models (LLMs) in generating reasoning paths (RPs) for given questions.

![](images/7d2e5e4fbe5e8f7589b8066fea6dff2a31b7d90dd65d2f785ab1da23bf284b69.jpg)

Figure 4: Word Cloud of Internal Mistakes for LLAMA3  
![](images/25cead717b79d51e9b0403e76012c1643a7c30dd28cde03cd2cc24fbefc8d7b8.jpg)  
Figure 5: Word Cloud of Internal Mistakes for GPT-3.5- TURBO

## A.10.1 Chain of Thought (CoT) Prompting

CoT prompting explicitly requires LLMs to reason through the question step by step. We utilize zeroshot prompting to generate RPs in our datasets. The prompt is defined as follows:

System Message: You are a professional specialized in {subject}. You need to help me answer the given question. Notice that you need to solve the question step by step and as detailed as possible. Do not jump to the answer directly. You mustfollow the RP format instructions. Human Message: {question}

## A.10.2 Few-Shot Prompting

Few-shot prompting provides the LLM with examples of how to solve problems using step-by-step reasoning. This approach helps guide the model in generating structured and detailed responses. The prompt is structured as follows:

System Message: You are a professional specialized in {subject}. Your task is to answer the given question using step-by-step reasoning. Follow the examples provided, breaking down your thought process into

![](images/afd2997ce3fc279ea3eec9f03018dea69baabeb676f9c40f827de669c2f3c98c.jpg)

## A.10.3 Least-to-Most Prompting

The Least-to-Most approach involves breaking down complex problems into simpler subproblems, solving them in order of increasing complexity, and using those solutions to address the main question. This strategy is particularly useful for tackling intricate problems. The prompt is structured as follows:

System Message: You are an expert problem solver specialized in {subject}. Your task is to break down and solve complex problems using the Least-to-Most approach. This means you’ll divide the main problem into simpler sub-problems, solve them in order ofincreasing complexity, and use those solutions to address the main question.

Human Message: Let’s solve problems using the Least-to-Most approach. Here’s an example:

[An example demonstrating the Least-to-Most approach is provided here]

Now, please use this Least-to-Most approach to solve the following problem. Break it down into simpler sub-problems, solve them in order, and then use those solutions to address the main question: {question}

Each of these prompting strategies aims to elicit detailed, step-by-step reasoning from the LLM, enabling us to generate high-quality reasoning paths for analysis and comparison.

## A.11 Human Evaluation Criteria

Annotator Profile: The evaluation was conducted by a group of 10 individuals: 7 males and 3 females. The age range of the annotators was 23-30 years old, with a median age of 25. All annotators hold technical degrees spanning mathematics, computer science, and statistics, ensuring their capability to comprehend the logic behind the generated rationales effectively. Their educational backgrounds are as follows:

• 1 Assistant Professors (1 in Computer Science)

• 6 PhD candidates (1 in Computer Science, 4 in Data Science, 1 in Statistics)

• 3 Master’s students (1 in Data Science, 1 in Electrical Engineering, 1 in Computational Mathematics)

Geographically, the annotators represent two countries:

• 3 from the United States

• 7 from China

Professionally, 8 are currently in academia (1 assistant professors, 5 PhD candidates, 2 Master’s students), while 2 work in industry with Master’s degrees and 1-3 years of relevant work experience related to technology.

Ethical Considerations and Consent: Prior to participating in the evaluation process, all annotators were provided with information detailed the study’s objectives, the nature of their participation, and how their data would be utilized. Specifically, annotators were informed that their ratings, demographic information, and any generated "golden" CoTs would be used for research purposes and potentially published anonymously. They were assured of the confidentiality of their personal information and the anonymization of their responses in any resulting publications. Annotators were also informed of their right to withdraw from the study at any point and request the removal of their data. The data retention policy, including the duration of data storage and the method of eventual deletion, was clearly outlined. Furthermore, annotators were provided with contact information for the research team to address any concerns or questions about their data usage.

Evaluation Instruction: Human evaluators were asked to rate the generated Chain of Thought (CoT) responses on two main criteria:

1. Overall Quality [1-5]: This criterion assesses whether the generated response answers the question in a well-justified manner. The scale is interpreted as follows:

• 1: Incomprehensible and completely incorrect. The response is unintelligible or entirely unrelated to the question.

• 2: Mostly incorrect with major flaws in reasoning. The response may be partially related to the question but contains significant errors or misunderstandings.

• 3: Partially correct but with notable gaps or minor errors. The response addresses the question but lacks full justification or contains some inaccuracies.

• 4: Mostly correct with minor imperfections. The response is well-justified and accurate, with only slight room for improvement.

• 5: Clear, correct, and fully justified. The response comprehensively answers the question with sound reasoning and no errors.

2. Coherency [1-5]: This criterion evaluates whether the whole generated response makes sense, regardless of its correctness in addressing the context. The scale is interpreted as follows:

• 1: Completely incoherent. The response is a jumble of words or concepts with no logical flow or structure.

• 2: Mostly incoherent with occasional comprehensible parts. The response has severe issues with logical flow, making it very difficult to follow.

• 3: Partially coherent but with noticeable lapses in logic or structure. The response has a basic structure but contains confusing or disconnected elements.

• 4: Mostly coherent with minor clarity issues. The response has a clear logical flow with only slight ambiguities or structural weaknesses.

• 5: Perfectly coherent and easy to understand. The response has a clear, logical structure with smooth transitions between ideas.

The overall score for each evaluated response is calculated as the average of these two metrics.

In addition to manually evaluating the best CoT responses (based on our method) and a randomly chosen CoT from SC, evaluators were also tasked with creating a "golden" CoT when necessary so that we have a reference available to calculate the BARTScore (Yuan et al., 2021). This process involved:

1. Reviewing a random CoT for human-like reasoning.

2. Assessing whether the flow of logic closely resembles what a human solver would do, considering:

• Natural, step-by-step reasoning processes

• Logical order of steps

• Inclusion of relevant intermediate calculations or considerations

• Appropriate level of detail for humanlike problem-solving

3. Rewriting the CoT if it did not closely resemble human-like reasoning, ensuring:

• Maintenance of the correct answer while improving the reasoning process

• Structure reflecting human approach to problem-solving

• Clear, concise, and easy-to-follow response

This comprehensive evaluation process ensures a thorough assessment of the quality and coherency of generated CoT responses, as well as the creation of human-like golden standards when needed. See Table 9 for two examples.

## A.12 Evaluation Metric for Accuracy-Cost Trade-Off

To quantitatively assess the trade-off between accuracy and cost, we introduced a custom metric that balances both factors. This metric normalizes the accuracy and cost values and computes a weighted average to provide a single score representing the overall performance of a method.

Let acc denote the accuracy of a method, and cost denote the computational cost, measured as the number of samples generated. Additionally, let sc\_acc and sc\_cost represent the accuracy and cost of the Self-Consistency (SC) method, respectively. Let single\_sample\_acc and direct\_cost denote the accuracy from using only the first sample’s answer and the cost of the direct sampling method, respectively.

The metric is defined as:

metric = 0.5 acc\_factor+0.5 cost\_factor (4)

where acc\_factor and cost\_factor are normalized values of accuracy and cost, calculated as follows:

$$
\begin{array} { r } { \mathrm { a c c \_ f a c t o r } = \left\{ \begin{array} { l l } { 1 } & { \mathrm { i f ~ a c c \ge s c \_ a c c } } \\ { 0 } & { \mathrm { i f ~ a c c \le s a m \_ a c c } } \\ { \frac { \mathrm { a c c - s a m \_ a c c } } { \mathrm { s c \_ a c c - s i n g l e \_ a c c } } } & { \mathrm { o t h e r w i s e } } \end{array} \right. } \end{array}\tag{5}
$$

$$
\begin{array} { r } { \mathrm { c o s t \_ f a c t o r } = \left\{ \begin{array} { l l } { 1 } & { \mathrm { i f \mathrm { c o s t } \le d r \mathrm { \_ c o s t } } } \\ { 0 } & { \mathrm { i f \mathrm { c o s t } \ge \mathrm { s c \mathrm { \_ c o s t } } } } \\ { \frac { \mathrm { s c \mathrm { \_ c o s t } \mathrm { \_ c o s t } } } { \mathrm { s c \mathrm { \_ c o s t } \mathrm { - d i r \mathrm { \_ c o s t } } } } } & { \mathrm { o t h e r w i s e } } \end{array} \right. } \end{array}\tag{6}
$$

The acc\_factor is normalized to be between 0 and 1, where 1 corresponds to an accuracy greater than or equal to the SC method, and 0 corresponds to an accuracy less than or equal to the accuracy using just the first sample’s answer. Similarly, the cost\_factor is normalized to be between 0 and 1, where 1 corresponds to a cost less than or equal to the direct sampling method, and 0 corresponds to a cost greater than or equal to the SC method. The metric function calculates the weighted average of acc\_factor and cost\_factor, giving equal importance to both accuracy and cost. A higher value of the metric indicates a better trade-off between accuracy and cost. This function enables us to compare different methods and configurations based on their ability to achieve high accuracy while minimizing computational cost.

## A.13 Reproducibility

To ensure reproducibility of our results:

• We set a fixed random seed (42) for all randomized processes.

• All experiments were run using Python 3.8.10 in a conda environment. The full list of dependencies and their versions can be found in the requirements.txt file in our repository.

## B Appendix: Additional Results

## B.1 Impact of Base Estimator:

The performance of different sufficiency scoring models, as summarized in Table 10, identifies Logistic Regression as the most effective model in terms of accuracy and sample utilization. This finding shows the importance of selecting an appropriate sufficiency scoring model to maximize the benefits of the RASC approach. These results are obtained by training the sufficiency scoring models on the training set and then fine-tuning the best set of hyperparameters (N and T) using the customized metrics. The final evaluation is performed on the test set to ensure the robustness of the model.

Table 9: Comparison of Best CoT, SC CoT, and Golden CoT with Human Evaluation
<table><tr><td colspan="2">Sample Question</td><td>AnswerRASC Rationale</td><td>SC Rationale</td><td>Golden CoT</td><td></td><td>Ratings (Qua, Coh)</td><td>SC</td><td></td></tr><tr><td>1</td><td>Elvis starts driv- ing from his house and trav- els west for 5</td><td>54 miles hours. Then</td><td>If Elvis traveled west for 5 hours at 18mph, he covered 5 x 18 = 90 miles. When he traveled east for 8 hours at 18mph, he covered 8 x 18 = 144 miles. The distance he is from his house</td><td>90 miles. When he</td><td>If Elvis drove west he covered a dis- tance of 5 * 18 = turned around and drove east for 8 8 hours at 18mph, hours at 18mph, he so he covers 8 * 18 covered a distance of = 144 miles to the 8 * 18 = 144 miles. east. The total dis-</td><td>Elvis drove for 5 for 5 hours at 18mph, hours at 18mph, so he covered 5 * 18 = 90 miles to the west. He then turns around and drives for</td><td>Best 5,5</td><td>1,3</td></tr><tr><td></td><td></td><td>the No</td><td>The</td><td>founders of</td><td>now west, he is 90 - 144 = -54 miles away. So, we need more information to deter- mine the distance he is from his house. The founders of The</td><td></td><td></td><td></td></tr></table>

Note: Qua = Quality, Coh = Coherency. Ratings are on a scale of 1-5, with 5 being the highest.

Among the sufficiency scoring models evaluated Logistic Regression achieves the highest accuracy of 46.0% while requiring the lowest average number of samples (5.87) compared to other models. This indicates that it effectively captures the relationship between the features extracted from the RP and the likelihood of hallucination, which allows RASC to make informed decisions during the weighted majority voting process.

Table 10: Performance Comparison of Sufficiency Scoring Models
<table><tr><td>Model</td><td>Accuracy (%)</td><td>Num. Samples</td></tr><tr><td>Random</td><td>41.9</td><td>9.77</td></tr><tr><td>NB</td><td>45.9</td><td>7.91</td></tr><tr><td>LR</td><td>46.0</td><td>7.87</td></tr><tr><td>RF</td><td>45.8</td><td>8.38</td></tr><tr><td>HHEM</td><td>42.4</td><td>9.92</td></tr></table>

Table 11: <sup>\*</sup>HHEM: Hallucination Detector Model based on microsoft/deberta-v3-base, initially trained on NLI data

The accuracy of Random model drops below the baseline of Self-Consistency. The poor performance of the Random model, which assigns sufficiency scores randomly, emphasizes the importance of using a well-designed scoring model in the RASC approach. Without a meaningful assessment of the generated content’s quality and consistency, the weighted majority voting process cannot effectively distinguish between reliable and unreliable samples, leading to suboptimal results.

The HHEM Model, which is a DeBERTa-based hallucination detector sourced from Hugging Face (Honovich et al., 2022), does not perform as well as the other models in this context. This suggests that relying solely on a pre-trained model without considering the specific characteristics and requirements of the RASC approach may not yield the best results. The superior performance of models like Logistic Regression (LR), Naive Bayes (NB), and Random Forest (RF), which utilize manual feature engineering tailored to the RASC framework, highlights the importance of crafting features that capture the nuances of the generated content as we discussed in the method section.

## B.2 Statistical Significance

To rigorously evaluate the performance of RASC, we conducted statistical significance experiments across multiple benchmarks using various language models. The comparison between RASC (Reasoning-Aware Self-Consistency) and SC (Self-Consistency) methods reveals interesting patterns across different reasoning types. In terms of correctness, Tables 18 show no statistically significant differences between RASC and SC across common sense, mathematical, and symbolic reasoning tasks. However, the steps comparison in Tables 19 demonstrates that RASC consistently requires significantly fewer steps than SC across all reasoning types, with p-values of 0 indicating strong statistical significance. This holds the same for AC and RASC comparison as demonstrated in Table 15 and Table 16 These results suggest that while RASC maintains comparable correctness to SC, it achieves this with substantially improved efficiency in terms of the number of steps required.

Table 12: Performance and Time Analysis of Methods Using Llama2.
<table><tr><td>Method</td><td>Accuracy (%)</td><td>Inference Time (s)</td><td>Non- Inference Time (s)</td><td>Total Time (s)</td></tr><tr><td>SC</td><td>38.7</td><td>560.00</td><td>0.01</td><td>560.01</td></tr><tr><td>ESC</td><td>39.1</td><td>313.32</td><td>0.40</td><td>313.72</td></tr><tr><td>AC</td><td>38.0</td><td>263.62</td><td>0.54</td><td>264.16</td></tr><tr><td>RASC</td><td>39.0</td><td>134.96</td><td>2.05</td><td>137.01</td></tr></table>

Note: All values are averages per 1 question.

Table 13: Pearson Correlation of Different Metrics with Human Ratings
<table><tr><td>Metric</td><td>Pearson Correlation</td></tr><tr><td>RASC Score</td><td>0.68</td></tr><tr><td>BARTScore</td><td>0.52</td></tr><tr><td>BLURT</td><td>0.58</td></tr><tr><td>CTC</td><td>0.65</td></tr></table>

Note: Higher correlation indicates closer alignment with human judgments. All correlations are statistically significant (p < 0.01).

Note: SC stands for Self-Consistency, a baseline method for comparison.

## B.3 Additional Performance and Time Analysis

This section focuses on the performance and time analysis of the open-source Llama2 model.

Table 14 compares different methods using the Llama2 model. RASC achieves the highest accuracy (38.86%) while significantly reducing inference time. Compared to SC, RASC improves accuracy by 0.33 percentage points and reduces total time by 66.23

These results demonstrate RASC’s effectiveness in enhancing both performance and time efficiency. While we don’t provide direct cost analysis for closed-source models, the substantial reduction in inference time achieved by RASC would likely translate to significant cost savings in scenarios where API calls are charged based on usage time.

Table 14: Performance and Time Analysis of Methods Using Llama2.
<table><tr><td>Method</td><td>Accuracy (%)</td><td>Inference Time (s)</td><td>Non- Inference Time (s)</td><td>Total Time (s)</td></tr><tr><td>SC</td><td>38.7</td><td>560.00</td><td>0.01</td><td>560.01</td></tr><tr><td>ESC</td><td>39.1</td><td>313.32</td><td>0.40</td><td>313.72</td></tr><tr><td>AC</td><td>38.0</td><td>263.62</td><td>0.54</td><td>264.16</td></tr><tr><td>RASC</td><td>39.0</td><td>134.96</td><td>2.05</td><td>137.01</td></tr></table>

Note: All values are averages per 1 question.

Table 15: Comparison of RACS and AC Methods on Correctness
<table><tr><td>Reasoning Type</td><td>Mean Difference</td><td>P-value</td><td>95% CI</td><td>Significant</td></tr><tr><td>Common Sense</td><td>-0.0075</td><td>0.6697</td><td>[-0.0565, 0.0414]</td><td>No</td></tr><tr><td>Mathematical</td><td>-0.004</td><td>0.745</td><td>[-0.0384, 0.0383]</td><td>No</td></tr><tr><td>Symbolic</td><td>0.0033</td><td>0.9044</td><td>[-0.0738, 0.0805]</td><td>No</td></tr></table>

Table 16: Comparison of RACS and AC Methods on Steps
<table><tr><td>Reasoning Type</td><td>Mean Difference</td><td>P-value</td><td>95% CI</td><td>Significant</td></tr><tr><td>Common Sense</td><td>-3.4301</td><td>&lt;0.0001</td><td>[-4.2164, -2.6439]</td><td>Yes</td></tr><tr><td>Mathematical</td><td>-7.4156</td><td>&lt;0.0001</td><td>[-8.0905, -6.7408]</td><td>Yes</td></tr><tr><td>Symbolic</td><td>-7.7112</td><td>&lt;0.0001</td><td>[-9.4171, -6.0052]</td><td>Yes</td></tr></table>

## B.4 Comparison with Existing NLG Metrics:

To evaluate the effectiveness of our sufficiency scoring method, we compared it against three popular automated metrics for natural language generation: BARTScore (Yuan et al., 2021), BLURT (Sellam et al., 2020), and CTC (Deng et al., 2021). Using the same 100 samples from the faithfulness analysis, we calculated the Pearson correlation between these scores and human-annotated quality ratings.

As shown in Table 13, RASC’s sufficiency scores demonstrate a higher correlation with human ratings (0.68) compared to BARTScore (0.52), BLURT (0.58), and CTC (0.65). This suggests that our scoring method more closely aligns with human judgments of CoT quality in reasoning tasks, validating its effectiveness in assessing the quality of generated reasoning paths. The substantial improvement over BARTScore and the slight edge over BLURT and CTC underscore RASC’s capability to capture nuances in reasoning quality that align more closely with human evaluations.

## B.5 Test Data Results

To evaluate RASC’s generalizability, Fig. 6 presents the performance comparison between RASC and other methods on this dataset.

## C Theoretical Analysis of Reasoning-Aware Self-Consistency

In this section, we provide a formal theoretical justification for the design of the Reasoning-Aware Self-Consistency (RASC) framework. Our analysis is grounded in information theory and demonstrates how RASC optimizes inference-time reasoning through a dual information gain framework that incorporates both answer consistency and reasoning path quality.

## C.1 Preliminaries and Notation

Let A denote the set of possible answers and let $p ( a )$ be the probability mass function over A. The entropy of the answer distribution is given by:

$$
H ( A ) = - \sum _ { a \in A } p ( a ) \log p ( a ) .
$$

A higher entropy $H ( A )$ implies greater uncertainty in the answer distribution, which corresponds to lower consistency. The goal of selfconsistency-based inference methods is to iteratively refine the answer distribution such that $H ( A )$ decreases over successive samples.

Now, let R denote the set of all possible reasoning paths. Given an answer $a \in A .$ , we define the conditional entropy of reasoning paths given an answer as:

$$
H ( R | A ) = - \sum _ { a \in A } p ( a ) \sum _ { r \in R } p ( r | a ) \log p ( r | a ) .
$$

This quantity measures the uncertainty in the reasoning paths that lead to a particular answer. Since RASC is designed to enhance the coherence and quality of reasoning paths, it aligns with the objective of reducing $H ( R | A )$ after an answer has been proposed.

Table 17: Comparison of RACS and AC Methods on Steps
<table><tr><td>Reasoning Type</td><td>Mean Difference</td><td>P-value</td><td>95% CI</td><td>Significant</td></tr><tr><td>Common Sense</td><td>-3.4301</td><td>&lt;0.0001</td><td>[-4.2164, -2.6439]</td><td>Yes</td></tr><tr><td>Mathematical</td><td>-7.4156</td><td>&lt;0.0001</td><td>[-8.0905, -6.7408]</td><td>Yes</td></tr><tr><td>Symbolic</td><td>-7.7112</td><td>&lt;0.0001</td><td>[-9.4171, -6.0052]</td><td>Yes</td></tr></table>

Table 18: Comparison of RASC and SC Methods on Correctness
<table><tr><td>Reasoning Type</td><td>Mean Difference</td><td>P-value</td><td>95% CI</td><td>Significant</td></tr><tr><td>Common Sense</td><td>-0.0075</td><td>0.6697</td><td>[-0.0565, 0.0414]</td><td>No</td></tr><tr><td>Mathematical</td><td>-0.0068</td><td>0.5819</td><td>[-0.0412, 0.0275]</td><td>No</td></tr><tr><td>Symbolic</td><td>0.0067</td><td>0.8104</td><td>[-0.0705, 0.0839]</td><td>No</td></tr></table>

## C.2 Information Gain and Sampling Efficiency

The information gain from each sample is defined as the reduction in uncertainty of the answer distribution:

$$
I G = H ( A _ { \mathrm { p r i o r } } ) - H ( A _ { \mathrm { p o s t e r i o r } } ) .
$$

For classical self-consistency methods (e.g., Self-Consistency (SC), Early Stopping Self-Consistency (ESC), Adaptive Consistency (AC)), the information gain is driven solely by answer consistency. That is, we define:

$$
I G _ { \mathrm { a n s } } = f ( c _ { i } ) ,
$$

where $c _ { i }$ is a consistency metric for the i-th sample, and $f : \mathbb { R }  \mathbb { R }$ is a function characterizing how consistency influences information gain. The specific form of $f$ varies across methods: for instance, ESC applies a sliding window to assess convergence, whereas AC employs an adaptive sequence check.

In contrast, RASC incorporates reasoning path quality into the information gain model. Specifically, the information gain is given by:

$$
I G _ { \mathrm { a n s - R P } } = f ( c _ { i } ) + g ( r _ { i } ) ,
$$

where $r _ { i }$ represents the quality of the reasoning path associated with the i-th sample, and $g : \mathbb { R }  \mathbb { R }$ is a function capturing the contribution of reasoning coherence and correctness to overall information gain. The augmentation by $g ( r _ { i } )$ ensures that the refinement of both answer consistency and reasoning quality contributes to entropy reduction.

## C.3 Stopping Condition and Convergence

The sampling process in RASC is governed by an optimization criterion where sampling terminates when the cumulative information gain exceeds a predefined threshold T:

$$
\sum _ { i = 1 } ^ { n } I G _ { i } \geq T .
$$

Given the dual contribution of answer consistency and reasoning coherence in RASC, the total entropy $H ( A ) + H ( R | A )$ decreases at a faster rate compared to answer-only self-consistency methods. That is, for a given number of samples $n ,$ we have:

$$
H _ { \mathrm { R A S C } } ( A , R | n ) < H _ { \mathrm { S C } } ( A | n ) ,
$$

where $H _ { \mathrm { R A S C } } ( A , R | n )$ and $H _ { \mathrm { S C } } ( A | n )$ denote the total entropy under RASC and SC, respectively, after n samples. This inequality formalizes the efficiency of RASC, demonstrating that fewer samples are required to reach the stopping criterion.

## C.4 Implications and Conclusion

The theoretical analysis yields the following key conclusions:

1. Reduction in Entropy: Answer-level features contribute to minimizing $H ( A )$ , while reasoning-level features contribute to minimizing $H ( R | A )$ . The combination ensures a more rapid decrease in overall uncertainty.

2. Enhanced Information Gain: The presence of $g ( r _ { i } )$ in RASC ensures that each sample contributes more effectively to uncertainty reduction, thereby accelerating convergence.

Table 19: Comparison of RASC and SC Methods on Steps
<table><tr><td>Reasoning Type</td><td>Mean Difference</td><td>P-value</td><td>95% CI</td><td>Significant</td></tr><tr><td>Common Sense</td><td>-34.7975</td><td>&lt;0.0001</td><td>[-35.0068, -34.5882]</td><td>Yes</td></tr><tr><td>Mathematical</td><td>-32.5354</td><td>&lt;0.0001</td><td>[-32.7298, -32.3409]</td><td>Yes</td></tr><tr><td>Symbolic</td><td>-32.4240</td><td>&lt;0.0001</td><td>[-32.9474, -31.9007]</td><td>Yes</td></tr></table>

![](images/788efb827e0bce1a0b222004716690017dd00cf15dfcd569ea6f2d828164c780.jpg)  
Figure 6: Performance of models on out-of-distribution datasets using GPT-3.5 Turbo, assessing method’s robustness across diverse reasoning tasks.

Table 20: Answer-Level and Reasoning-Level Feature Extraction Example.
<table><tr><td>Feature</td><td>Example</td></tr><tr><td>Answer-Level Features</td><td></td></tr><tr><td>Local-Consistency  $( a _ { t }  a _ { t - 1 } )$ </td><td> $\mathrm { A n s 1 } = 3 , \mathrm { A n s 2 } = 2 \cdot$  → Local-Consistency = 0; Ans1 = 3, Ans2 = 3 → Local-Consistency  $= 1$ </td></tr><tr><td>Global-Consistency  $( a _ { t }  a _ { 1 } , . . . , a _ { t - 1 } )$ </td><td> $\mathrm { P r e v \_ a n s = [ A , B ] , C u r \_ a n s = A \to G l o b a l - C o n s i s t e n c y = 1 ; P r e v \_ a n s = [ A , B ] , C u r \_ a n s = A \to 0 }$   $\mathbf { C }  \mathbf { G l o b a l - C o n s i s t e n c y = 0 }$ </td></tr><tr><td>Parsing-Error (at)</td><td>Ans: error → Parsing-Error = 1; Ans: 2 → Parsing-Error = 0</td></tr><tr><td>Reasoning-Level Features</td><td></td></tr><tr><td>RP-Length Num-of-Steps  $\left( r _ { t } \right)$ </td><td> $\mathrm { R P } \mathrm { : } \mathrm { " T l o v e } \mathrm { L L M " }  \mathrm { R P } \mathrm { - } \mathrm { L e n g t h } = 3$  RP: &quot;Step1:xxx, Step2:xxx&quot; → Num-of  $- S _ { \mathrm { t e p s } } = 2$ </td></tr><tr><td>Step-Relevance  $\left( r _ { t } \right)$ </td><td>Step1: Paper reviewer loves LLMs; Step2: They use LLM to review my paper →</td></tr><tr><td>Question-Relevance</td><td> $\mathrm { S t e p { - } R e l e v a n c e } = 3 / 7$ </td></tr><tr><td> $( r _ { t }  Q )$ </td><td>Question: John loves lego, RP: Bob has 2 legos → Question-Relevance = 0.33; Question: John loves lego, RP: John has 2 legos → Question-Relevance = 0.66</td></tr><tr><td>Error-Admitting (rt)</td><td>RP: It seems that I made a mistake in the previous steps → Error-Admitting = 1</td></tr><tr><td>Local-Relevance</td><td>RP1: I love LLM, RP2: I love LLM → Local-Relevance = 1; RP1: I love LLM, RP2:</td></tr><tr><td> $( r _ { t }  r _ { t - 1 } )$  Global-Relevance</td><td>Bob hates LLM → Local-Relevance = 0.33</td></tr><tr><td></td><td>RP1-2: [I love LLM, LLM is good], RP3: I love LLM → Global-Relevance = 0.67;</td></tr><tr><td> $( r _ { t }  r _ { 1 } , . . . , r _ { t - 1 } )$ </td><td>RP1-2: [I love LLM, LLM is good], RP3: Life is  $\mathrm { g o o d  G l o b a l \mathrm { - R e l e v a n c e } = 0 . 3 3 }$ </td></tr></table>

3. Empirical Consistency: Our results confirm that RASC requires fewer samples than ESC and AC while maintaining accuracy, implying that the expected information gain from reasoning evaluation $g ( r _ { i } )$ satisfies:

$$
\mathbb { E } [ g ( r _ { i } ) ] > 0 .
$$

4. Sufficiency Function Validity: The sufficiency function used in RASC effectively captures reasoning quality, ensuring that the decision to stop sampling is based on a meaningful reduction in uncertainty.

While the current formulation of $g ( r _ { i } )$ has demonstrated empirical success, future research could explore optimizing its structure via feature selection or more sophisticated scoring functions.