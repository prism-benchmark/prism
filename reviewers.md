PRISM: A Multi-Dimensional Benchmark for Evaluating LLM Peer Reviewers
Download PDF
Ngoc Phan, Toan Huynh, Tran Khanh Thanh, Duy A. Nguyen, Nguyen Pham Tuan Anh, Thanh Nguyen, Nitesh V. Chawla, Wray Buntine, Kok-Seng Wong, Khoa D Doan, Binh Nguyen 
05 May 2026 (modified: 29 May 2026)
NeurIPS 2026 Evaluations and Datasets Track Submission
Evaluations and Datasets Track, Senior Area Chairs, Area Chairs, Reviewers, Authors
Revisions
CC BY 4.0
Keywords: Peer review evaluation, large language models, argument mining
TL;DR: PRISM benchmarks LLM peer reviewers against human experts across four scientifically grounded dimensions, revealing that each system excels in a distinct niche but no single system matches human competence across all dimensions.
Abstract:
The rapid growth in submissions to machine learning venues has strained the scientific peer-review system and intensified interest in LLM-based automated peer reviewers. However, how good these systems are actually, especially compared to expert humans at catching scientific gaps, remains poorly understood. In this work, we introduce PRISM (Peer Review Intelligence via Structured Multi-dimensional assessment), a benchmarking framework that evaluates review quality across four dimensions: Depth of Analysis, Novelty Assessment, Flaw Identification & Major Issues Prioritization, and Multi-dimensional Constructiveness. Unlike most existing evaluations based on surface-level metrics like ROUGE and BLEU, or unconstrained LLM-as-a-judge prompting that conflates fluency with rigor, PRISM grounds each dimension in argument mining, retrieval-augmented verification, and consensus-based scoring. We apply PRISM to benchmark five leading automated reviewer systems and expert human reviewers on a stratified corpus of reviews from ICLR, ICML, and NeurIPS. The results reveal that LLMs can match or beat human experts on individual dimensions: comparable depth of analysis, stronger novelty verification, and highly accurate critique prioritization. However, no single system consistently matches the balanced performance of the human baseline across all dimensions at once. Each exhibits a distinct specialization profile with characteristic blind spots---failure modes that aggregate metrics miss entirely. The implication is that LLM reviewers are best understood as targeted supplements to human review, effective within specific dimensions, but unreliable as standalone replacements.

Review Mode: Double-blind (default; anonymized submission)
Dataset Submission: This submission includes a dataset.
Croissant File:  json
Dataset URL: https://huggingface.co/datasets/anoyresearcher/prism_paper_data
Code URL: https://anonymous.4open.science/r/PRISM-NeurIPS26-B3FE/
Financial Support:  Ngoc Phan
Primary Area: Language and multimodal language models (e.g., text generation, summarization, VQA)
Contribution Type: Human centered and interaction based evaluations, e.g., user studies, human-in-the-loop evaluation, red-teaming, human-AI interaction evaluation.
LLM Usage: Editing (e.g., grammar, spelling, word choice)
Author Acknowledgements: CONTRIBUTION ACKNOWLEDGEMENT: Please confirm that the main paper clearly articulates the evaluative role of the contribution, including what claims it supports, under which assumptions these claims hold, and its limitations. For datasets, the submission should describe how the dataset is intended to be used meaningfully in evaluative practice rather than as an endpoint., CHECKLIST CONFIRMATION: In order to improve the rigor and transparency of research submitted to and published at NeurIPS, authors are required to complete a paper checklist and include it in the paper PDF. See https://neurips.cc/public/guides/PaperChecklist and the provided 2026 sample LaTeX file. Papers not including the checklist in the paper PDF will be desk rejected. Please confirm that a paper checklist is included in the paper PDF., RESPONSIBLE REVIEWING: We acknowledge that every author on the program committee is obliged to conduct responsible ACing / reviewing according to the policy designed by the PC Chairs and relevant members of the organizing committee. Failure to do so may result in desk rejection or other serious consequences., ACADEMIC INTEGRITY: See the NeurIPS Code of Conduct (https://neurips.cc/public/CodeOfConduct) and the NeurIPS policy of Academic Integrity in Research Paper Submissions and Reviews (https://neurips.cc/Conferences/2026/ReviewerIntegrity). I acknowledge that I have read and commit to adhering to the NeurIPS Code of Conduct and the NeurIPS Academic Integrity Policy., DECLARATION: I confirm that the information provided in this form is accurate.
Reviewer Nomination:  Duy A. Nguyen
Submission Number: 3362
Filter by reply type...
Filter by author...
Search keywords...

Sort: Newest First
4 / 4 replies shown
Add:
Good problem, clever framework, polished presentation but not enough to justify the strongest claims
Official Reviewby Reviewer HRys12 Jul 2026, 06:40 (modified: 23 Jul 2026, 22:26)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer HRysRevisions
Summary:
This is an interesting and potentially useful evaluation framework whose construct validity is weaker than its presentation.

The authors have done a lot of work in terms of datasets and evaluations. The corpus, reviewer systems, evaluation dimensions, and other experiments and materials make a solid contribution. The idea of evaluating reviewer capabilities separately rather than consolidating everything into one review quality score is genuinely good.

However, almost all the objectivity heavily relies on LLM-generated labels, and several metrics favor exactly the systems that the paper later declares superior. The behavioral comparisons are interesting, but I do not fully trust the claims that particular systems are actually better reviewers than humans.

Contribution Type Check: Yes
Strengths:
The decomposition is much better than a single judge score. Separating depth, novelty, flaw finding, prioritization, and constructiveness is the correct direction.
It notices that “grounded novelty” is not the same as correct novelty judgment. That qualification is intellectually honest and important.
The paper is unusually revealing about system failure modes. The observation that a review can be extremely detailed while still practically useless is good.
The practical conclusion is sensible. Using LLMs as specialist assistants rather than autonomous reviewers is much more defensible.
Weaknesses:
The final formulas are deterministic, but the inputs to those formulas are still subjective LLM decisions. Decomposing a judgment makes it more traceable, but not necessarily more correct.
The flaw “ground truth” is circular. The flaw reference set is created by pooling flaws proposed by the human and all evaluated LLM systems, then asking an LLM judge which are valid.
The system comparison is heavily confounded. The differences between systems cannot cleanly be attributed to their review architecture. The paper sometimes makes architecture-level claims that the experimental design cannot isolate.
Ethical Concerns: No or very minor ethics concerns only
Reproducibility: Partly
Dataset Assessment: Yes
Limitations:
The benchmark has not established construct validity - whether the four metrics really measure the concepts named after them.
The flaw-identification ground truth is circular.
The named baseline systems are not always the original systems.
Humans and automated reviewers may not receive equivalent evidence, and the “human baseline” needs clearer interpretation.
Questions:
Does breaking one subjective LLM judgment into many smaller LLM judgments reduce bias, or merely make the same bias more structured?
Why was the robustness study limited to one alternative evaluator and a subset of 250 papers?
Could the evaluator prefer patterns commonly produced by LLMs, premises, structures, and verbosity?
Rating: 4: Borderline accept: Technically solid paper where reasons to accept outweigh reasons to reject, e.g., limited evaluation. Please use sparingly.
Confidence: 4: You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
Paper Formatting Concerns:
No.

LLM Policy: Yes
Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes
Add:
Review
Official Reviewby Reviewer rkTr24 Jun 2026, 18:25 (modified: 23 Jul 2026, 22:26)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer rkTrRevisions
Summary:
The paper introduces PRISM, a framework for scoring peer reviews along four separate dimensions: depth of analysis, novelty, flaw identification, constructiveness. Each dimension has a pipeline that extracts evidence, classifies them, and computes a score. The authors apply this to five LLM systems and a human baseline over 1,000 papers, using Gemini 2.5 Flash Lite as the judge. The main finding is that each LLM system excels on one dimension but none balances all four like humans, supporting their use as specialized assistants rather than replacements.

Contribution Type Check: Yes
Strengths:
The proposed framework has good design, mirroring more closely with how a good review would look like, decomposing a hollistic llm score into different dimensions, priotizing quality of the review rather than just sounding "fluent".
Relatively large scale dataset with 1000 papers collected from top venues over the years, with good sampling methodologies.
Rigourous experiments.
Easy to read and honest about the limitations/findings.
Weaknesses:
Correlation analysis to the final accept/reject decision still shows that human reviews actually reflect which papers get accepted while all the LLM systems give the same scores across paper quality. So in a way, this is a strong finding that LLM still can't match or beat human. It's worth putting this analysis into the main paper as readers can be confused (or misled) by the main findings that LLM reviews can already beat human (that's true on some dimensions but not overall).
No human validation for any step of the pipeline.
Ethical Concerns: No or very minor ethics concerns only
Reproducibility: Yes
Reproducibility Comments:
The authors released reproducible code/dataset

Dataset Assessment: Yes
Dataset Comments:
I have reviewed the dataset and the automated dataset reviewer report, and that all information is present and accessible.

Limitations:
yes

Questions:
For the flaw identification analysis, I believe the way recall is calculated would inflate LLM unfairly because the consensus ground truth is the total number of flaws identified by all LLMs + human; and LLM raises significicantly more flaws compared to humans. That means that you get credit for matching flaws you yourself defined as the target. Can the authors conduct a leave-one-reviewer-out setting when doing the evaluation?

Rating: 5: Accept: Technically solid paper, with high impact on at least one sub-area of AI or moderate-to-high impact on more than one area of AI, with good-to-excellent evaluation, resources, reproducibility, and no unaddressed ethical considerations.
Confidence: 3: You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Paper Formatting Concerns:
None

LLM Policy: Yes
Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes
Add:
Review
Official Reviewby Reviewer dQoh24 Jun 2026, 15:22 (modified: 23 Jul 2026, 22:26)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer dQohRevisions
Summary:
PRISM assesses the depth, novelty, flaw detection, and constructiveness of generated peer reviews.

It covers 1,000 papers, stratified by acceptance level and subject matter. The evaluation considers four dimensions: Depth of Analysis, Novelty Assessment, Flaw Identification & Prioritization, and Constructiveness.

Contribution Type Check: Yes
Strengths:
1.The evaluation dimensions are more detailed than those of a typical LLM judge. It breaks down reviews into ADUs, novel claims, flawed arguments, and atomic review comments, and then calculates metrics for each separately. This may enhance process-oriented oversight, rather than just focusing on conclusions.

2.Real-world data is crucial. Data comes from real top-tier ML conference papers and human reviews.

Weaknesses:
1.The reliance on LLM judges remains heavy. Although the evaluation process has been broken down into multiple structured pipelines, scoring still heavily relies on the LLM evaluator. Structured evaluation does not equate to objectivity.

2.The main evaluator is singular. The core is Gemini 2.5 Flash Lite; Mimo is only a subset for validation. Different judge families/prompts/version updates can alter fine-grained judgments.

3.Flaw recall may encourage excessive nitpicking. A model that raises numerous plausible concerns may improve its recall. Even if hallucinations are filtered, it may still reward critical questioning rather than genuinely insightful reviewers.

4.Novelty score does not equal correct novelty judgment. Please correct me if I'm wrong. In my understanding, a high novelty score indicates that the novelty claim is supported by literature, which is somewhat inconsistent with my understanding of novelty.

5.High risk of data contamination. ICLR/ICML/NeurIPS papers and OpenReview review data are mostly publicly available; modern models have likely encountered this content during training or retrieval.

Ethical Concerns: No or very minor ethics concerns only
Reproducibility: Yes
Dataset Assessment: Yes
Limitations:
Yes

Questions:
please refer to weaknesses

Rating: 2: Reject: For instance, a paper with technical flaws, weak evaluation, inadequate reproducibility and incompletely addressed ethical considerations.
Confidence: 4: You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
Paper Formatting Concerns:
NA

LLM Policy: Yes
Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes
Add:
The paper introduces PRISM, a benchmark for evaluating human- and LLM-generated scientific reviews. While the motivation and ideas to improve existing benchmarks are solid, I have conerns about the benchmark quality as there are not human validation of LLM judge outputs, on which the benchmark heavily relies.
Official Reviewby Reviewer R7Eh12 Jun 2026, 18:23 (modified: 23 Jul 2026, 22:26)Program Chairs, Senior Area Chairs, Area Chairs, Reviewers Submitted, Authors, Reviewer R7EhRevisions
Summary:
This paper introduces PRISM, a benchmark for evaluating human- and LLM-generated scientific reviews. The benchmark covers four dimensions: depth of analysis, novelty assessment, flaw identification, and multi-dimensional constructiveness. Each dimension is implemented through an LLM-as-a-judge pipeline. The authors collect a dataset of reviews spanning major AI conferences and benchmark five LLM reviewer systems on their framework. They conclude that no single system outperforms across all four dimensions, and that LLM reviewer systems can act as task-specific specialists but not as general-purpose replacements for human reviewers.

Contribution Type Check: Yes
Strengths:
The problem is very well motivated and timely, there is a need and large potential for LLMs to assist conferences with reviewing.
The motivation of the paper is strongly supported by evidence of reviewer overload, etc.
The four dimensions are reasonable and capture the essence of review quality.
The core idea of building this benchmark is strong: rather than having an LLM judge operate globally/holistically, the paper leverages a judge for each dimension.
The collected data spans more conferences than existing work, which is helpful for increasing generalizability.
The paper provides valuable insights into the performance of LLM review systems, especially that none performs well across all dimensions.
The writing is mostly easy to follow.
Weaknesses:
I see a major issue with the lack of validation of the benchmark construction.

Basically, you mention in lines 103 ff. the brittleness and issues of LLM judges, but then your entire benchmark construction relies on judges without any effort of human validation. I think this is a critical major weakness. To ensure high quality, I would expect rigorous human validation of the LLM judge outputs.
Example 1 for "Depth of Analysis": you use the prompt in Figure 10, but as you correctly mention the issues of LLMs in the introduction, there are no efforts to validate the output. Splitting compound sentences is not as trivial as it sounds, especially in academic writing, and in fact-checking there is work that specifically focuses on improving exactly this.
Example 2: novelty assessment is performed only against the title and abstract of the candidate work. But what if the claim is in the main paper? If it is in the main paper but not in the abstract, your pipeline would likely assign a unsupportive score. These cases are neither mentioned nor discussed. The only thing that would convince me here is to consider the full document.
The lack of validation applies to all steps of the benchmark constructio . This is a severe limitation in my opinion, as there is no knowledge about the quality and potential flaws in the data. Consequently, if we evaluate review systems, how do we know whether poor performance is due to the system or due to an issue in the data/score generation?
Essentially, I would expect a thorough comparison against human gold labels/outputs for each task where an LLM is used. This holds even for operations like extracting verbatim novelty claims etc.
Because benchmark quality is essential, and there is no human validation at all, I have to give a lower overall score. The paper would benefit from:
Exploring few-shot prompts as opposed to zero-shot prompts to see whether they improve scoring/extraction, etc. (there is not comparison of different approaches to use judges, extract data etc.)
An analysis of error cases and how frequent they are.
Validation and correlation with expert judgment.
If the authors address these concerns, I will consider raising my score. However, they may be too substantial for the rebuttal period.
Flaw identification may include poor-quality human reviews.

Are there any efforts to filter low-quality reviews? This is something you mention at the beginning of the paper, but it does not seem that you filter them out.
Scores may be inflated/deflated.

Take the Premise Ratio, for example. Assume there is one premise that supports more than one claim. In that case, the score would be deflated, despite none of the claims being without a premise.
Another issue I see with the DoA score is that it weights all aspects equally. However, an unsupported clarity aspect is less concerning than an unsupported novelty or methodology aspect, as the latter can quickly drive the decision of the PC.
RQ1 is framed in binary terms. But what if a review covers one claim in depth and another only superficially? The question should be framed more clearly to capture the degree of depth of analysis.

There is a risk that the reviews you collected contain LLM edits. Why not collect data from the pre-LLM era?

Minor: There are multiple spelling mistakes in Figure 1, e.g., "Agrument".

Ethical Concerns: No or very minor ethics concerns only
Reproducibility: Partly
Reproducibility Comments:
No code repo provided

Dataset Assessment: Partly
Dataset Comments:
I cannot find a link to the dataset nor git repo.

Limitations:
yes, but there could be a more rigorous discussion of limitations, please see weaknesses

Questions:
Please see weaknesses.

Rating: 2: Reject: For instance, a paper with technical flaws, weak evaluation, inadequate reproducibility and incompletely addressed ethical considerations.
Confidence: 3: You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Paper Formatting Concerns:
LLM Policy: Yes
Code Of Conduct Acknowledgement: Yes
Responsible Reviewing Acknowledgement: Yes