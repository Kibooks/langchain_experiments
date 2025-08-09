###################################################################################
# This file contains the chatgpt generated documents we used for testing the agent

import pandas as pd

senior_contract_content="""
SENIOR AI ENGINEER CONTRACT

This Employment Agreement ("Agreement") is made and entered into as of July 25, 2024, by and between AI Solutions Inc., a California corporation with its principal place of business at 123 Innovation Drive, San Francisco, CA 94105 ("Company"), and John Smith, an individual residing at 456 Elm Street, San Francisco, CA 94110 ("Employee").

1. POSITION AND DUTIES

1.1 Title: The Company agrees to employ the Employee as a Senior AI Engineer.

1.2 Duties: The Employee shall perform the duties and responsibilities as are customarily associated with this position and such other duties as may be assigned from time to time by the Company.

2. TERM OF EMPLOYMENT

2.1 Term: The term of this Agreement shall commence on August 1, 2024, and continue until terminated in accordance with Section 5 of this Agreement.

3. COMPENSATION AND BENEFITS

3.1 Salary: The Company shall pay the Employee an annual salary of $150,000 USD, payable in accordance with the Company’s standard payroll practices.

3.2 Bonus: The Employee is eligible for an annual performance bonus of up to 20 percent of the annual salary, based on the Company’s performance metrics.

3.3 Benefits: The Employee shall be entitled to participate in the Company’s standard benefits programs, including health insurance, retirement plans, and 20 days of paid time off, in accordance with the terms of such programs.

4. CONFIDENTIALITY AND INTELLECTUAL PROPERTY

4.1 Confidentiality: The Employee agrees to maintain the confidentiality of all proprietary information and trade secrets of the Company and its clients.

4.2 Intellectual Property: The Employee agrees that all inventions, discoveries, developments, and innovations created or conceived by the Employee during the term of employment shall be the sole property of the Company.

5. TERMINATION

5.1 Termination by Company: The Company may terminate this Agreement at any time with or without cause.

5.2 Termination by Employee: The Employee may terminate this Agreement at any time upon thirty (30) days’ written notice to the Company.

6. GENERAL PROVISIONS

6.1 Governing Law: This Agreement shall be governed by and construed in accordance with the laws of the State of California.

6.2 Entire Agreement: This Agreement constitutes the entire agreement between the parties and supersedes all prior agreements and understandings, whether written or oral.

IN WITNESS WHEREOF, the parties hereto have executed this Agreement as of the date first above written.

Jane Doe
Chief Executive Officer
AI Solutions Inc.

John Smith
"""
senior_contract_metadata = {"name": "Senior AI Engineer Contract", "type": "text"}

junior_contract_content = """
JUNIOR AI ENGINEER CONTRACT

This Employment Agreement ("Agreement") is made and entered into as of July 25, 2024, by and between AI Solutions Inc., a California corporation with its principal place of business at 123 Innovation Drive, San Francisco, CA 94105 ("Company"), and Emily Johnson, an individual residing at 789 Maple Avenue, San Francisco, CA 94110 ("Employee").

1. POSITION AND DUTIES

1.1 Title: The Company agrees to employ the Employee as a Junior AI Engineer.

1.2 Duties: The Employee shall perform the duties and responsibilities as are customarily associated with this position and such other duties as may be assigned from time to time by the Company.

2. TERM OF EMPLOYMENT

2.1 Term: The term of this Agreement shall commence on August 1, 2024, and continue until terminated in accordance with Section 5 of this Agreement.

3. COMPENSATION AND BENEFITS

3.1 Salary: The Company shall pay the Employee an annual salary of $90,000 USD, payable in accordance with the Company’s standard payroll practices.

3.2 Bonus: The Employee is eligible for an annual performance bonus of up to 10 percent of the annual salary, based on the Company’s performance metrics.

3.3 Benefits: The Employee shall be entitled to participate in the Company’s standard benefits programs, including health insurance, retirement plans, and 15 days of paid time off, in accordance with the terms of such programs.

4. CONFIDENTIALITY AND INTELLECTUAL PROPERTY

4.1 Confidentiality: The Employee agrees to maintain the confidentiality of all proprietary information and trade secrets of the Company and its clients.

4.2 Intellectual Property: The Employee agrees that all inventions, discoveries, developments, and innovations created or conceived by the Employee during the term of employment shall be the sole property of the Company.

5. TERMINATION

5.1 Termination by Company: The Company may terminate this Agreement at any time with or without cause.

5.2 Termination by Employee: The Employee may terminate this Agreement at any time upon thirty (30) days’ written notice to the Company.

6. GENERAL PROVISIONS

6.1 Governing Law: This Agreement shall be governed by and construed in accordance with the laws of the State of California.

6.2 Entire Agreement: This Agreement constitutes the entire agreement between the parties and supersedes all prior agreements and understandings, whether written or oral.

IN WITNESS WHEREOF, the parties hereto have executed this Agreement as of the date first above written.

Jane Doe
Chief Executive Officer
AI Solutions Inc.

Emily Johnson
"""
junior_contract_metadata = {"name": "Junior AI Engineer Contract", "type": "text"}

contract_csv_content_dict = [
    {
        "Company": "TechSolutions Inc",
        "Contract Duration (months)": 12,
        "Salary Range ($)": "80,000-100,000",
        "Termination Conditions": "30-day notice from either party",
        "Non-Compete Clause": "Yes - 12 months",
        "Benefits": ["Health insurance", "Stock options"]
    },
    {
        "Company": "DevMinds LLC",
        "Contract Duration (months)": 6,
        "Salary Range ($)": "70,000-90,000",
        "Termination Conditions": "Immediate termination for breach of contract",
        "Non-Compete Clause": "No",
        "Benefits": ["Remote work", "Flexible hours"]
    },
    {
        "Company": "Code Innovators",
        "Contract Duration (months)": 24,
        "Salary Range ($)": "90,000-120,000",
        "Termination Conditions": "60-day notice",
        "Non-Compete Clause": "Yes - 6 months",
        "Benefits": ["Health insurance", "401(k) matching"]
    },
    {
        "Company": "NextGen Software",
        "Contract Duration (months)": 18,
        "Salary Range ($)": "85,000-105,000",
        "Termination Conditions": "Termination upon project completion",
        "Non-Compete Clause": "No",
        "Benefits": ["Health insurance", "Education stipends"]
    },
    {
        "Company": "InnovateTech",
        "Contract Duration (months)": 12,
        "Salary Range ($)": "100,000-130,000",
        "Termination Conditions": "15-day notice after probation",
        "Non-Compete Clause": "Yes - 3 months",
        "Benefits": ["Paid parental leave", "Stock options"]
    },
    {
        "Company": "AgileByte Corp",
        "Contract Duration (months)": 6,
        "Salary Range ($)": "75,000-95,000",
        "Termination Conditions": "30-day notice",
        "Non-Compete Clause": "No",
        "Benefits": ["Health insurance", "Remote work options"]
    },
    {
        "Company": "Pixel Solutions",
        "Contract Duration (months)": 24,
        "Salary Range ($)": "85,000-115,000",
        "Termination Conditions": "45-day notice with severance",
        "Non-Compete Clause": "Yes - 12 months",
        "Benefits": ["Health insurance", "Performance bonus"]
    },
    {
        "Company": "BrightCode Ltd",
        "Contract Duration (months)": 12,
        "Salary Range ($)": "70,000-100,000",
        "Termination Conditions": "Termination with cause only",
        "Non-Compete Clause": "No",
        "Benefits": ["401(k)", "Paid time off"]
    },
    {
        "Company": "SkyNet Technologies",
        "Contract Duration (months)": 36,
        "Salary Range ($)": "110,000-150,000",
        "Termination Conditions": "Termination with 90-day notice",
        "Non-Compete Clause": "Yes - 18 months",
        "Benefits": ["Health insurance", "Relocation assistance"]
    },
    {
        "Company": "CloudWave Corp",
        "Contract Duration (months)": 12,
        "Salary Range ($)": "95,000-125,000",
        "Termination Conditions": "Immediate termination for unethical behavior",
        "Non-Compete Clause": "Yes - 6 months",
        "Benefits": ["Health insurance", "Stock options"]
    }
]

# Convert the dictionary data into a pandas DataFrame
contract_csv_content = pd.DataFrame(contract_csv_content_dict)
contract_csv_metadata = {"name": "Software Engineering positions contract terms data", "type": "csv"}

GML_content = """
Social media has become the world’s dominant vector for information
propagation. Over three billion people use social media
platforms such as Twitter and Facebook, and more than two thirds
of Americans consume their news primarily through social media
[10, 25]. As social discourse, business, and even government are
increasingly conducted on social media platforms, understanding
how information travels through online networks is key to the
study of the future of the Web.
When considering the dynamics of information propagation on
social media, two factors are most salient: what is being shared and
how. The former relates to content – What is being discussed? By
whom, and in association with which emotions? Is the information
reliable? – while the latter refers to the spatiotemporal patterns that
the information being shared induces on the online social network.
The dynamics of these patterns are complex: the path that information
takes on social media depends on the aggregation of
many individual decisions to share a piece of content. But each
decision distills the user’s personality, behavior, and emotional response
as they relate to a simple binary choice—whether to share
the information or not.
In this work, we ask whether the pattern in which information
spreads is indicative of its content. In particular, we consider the
following question: if we observe only how information propagates,
what can we infer about what is being propagated? We take a
machine learning approach to this problem, and in order to establish
that information dispersion is indicative of information content,
build predictive models of content from patterns of propagation.
Of course, the relationship between content and propagation
pattern can be quite simple. Individuals receiving a wedding invitation
from a couple are unlikely to forward it further, resulting in a
star-shaped path of information with the betrothed at the center. In
contrast, consider the spread of a secret. If each party to the secret
shares it with a single confidant, the pattern of propagation will
resemble a chain. Accordingly, training a classifier to determine
whether an information propagation pattern is associated with
an invitation or a secret would be easy. The associated cascades
would differ considerably under simple graph measures, such as
size, breadth, depth, and branching factor. Other content types,
however, may not be so distinct in their patterns of diffusion (see
Figure 1).
We hypothesize that more opaque aspects of content can be
accurately predicted from diffusion patterns alone. In this paper,
we test this theory on the task of predicting rumor veracity from Twitter propagation patterns, also known as cascades. Crucially,
we restrict the information available to completely exclude any
textual, temporal, or user-identifying data, leaving behind only the
anonymous topology of the propagation patterns of rumors through
Twitter. These patterns, modeled as simple directed graphs, reflect
the collective behavior of users engaging with and differentially
sharing rumors, and quite likely acting without verified knowledge
of their truthfulness. We refer to these carefully curated cascades
as sanitized cascades and discuss their preparation in detail.
Our hypothesis that rumor veracity can be inferred from cascade
topology arises from three observations from the literature.
First, individual users react differently to true and false content
[20]. Second, the collective opinions and actions of users can be
aggregated to produce accurate forecasts, for example in prediction
markets [5]. Third, in expectation, cascades surrounding true and
false content differ in their patterns of propagation [29].
Our results show that by combining appropriate representations
of cascades and their substructures with careful aggregation of the
collective behavior of users, it is possible to discern rumor veracity,
whereas simple metrics that capture global properties of cascades
are too coarse to be useful.
We choose the domain of sanitized rumor cascades on Twitter
because success therein evinces two particularly interesting
conclusions.
First, evidence that rumor veracity can be predicted from diffusion
patterns on Twitter suggests a surprising social interpretation:
although users spreading a rumor are likely unaware of its veracity
at the time of sharing, the emergent, collective signal arising from
the diffusion structure of the rumor through a crowd can, with
proper aggregation, be informative of veracity.
What makes the example of wedding invitation and secrets propagation
uninteresting to study is that participating users are aware
of the operative characteristic of the content and can adjust their
behavior accordingly. In establishing that diffusion patterns on
Twitter are informative of veracity even when users are locally
uncertain, we demonstrate how, with proper aggregation, weak
individual signals can be combined to produce useful predictions.
One of the unique contributions of our work is that we learn this
aggregation from data.
Second, mitigating the spread of misinformation on social media
is key to building a saferWeb. To this end, validating our hypothesis
on this task involves demonstrating a method for predicting a
rumor’s veracity from its diffusion pattern. Such a method seems
likely to be more robust to interference by malicious producers
of false content than does a model that relies on access to the
content itself or to user identities associated with the rumor. While a
single individual can fool content-based models by perturbing some
text or whitewashing their identity, attacking a model that takes
sanitized cascades as input requires changing the network topology,
an undertaking that inherently demands concerted malicious action
that spans many target users.
Our work draws on the same carefully curated data set as that
used in Vosoughi et al. [29]. One of the key findings of that study
is that false rumors, on average, spread deeper and faster through
a social network. While their work provides valuable descriptive
information, it reveals little about the predictive power of these
statistical attributes with respect to rumor veracity. Moreover, in the present paper we show that baseline models constructed to consider
the statistics they extract—and show to be statistically significantly
different, conditioned on rumor veracity—are not successful in
predicting veracity.
While true and false rumors induce measurably different cascades,
these disparities are not useful when trying to discriminate
between information and misinformation. In light of this, we
develop a model that extracts complex topological features from
anonymous rumor cascades to make accurate predictions about veracity.
In particular, we make use of graph kernels, wherein graphs
are embedded in a vector space, with dimensions corresponding to
attributes of motif-like substructures [18]. Here, a single Twitter
rumor cascade is represented as a graph that the kernel maps to a
point in the embedding space.
We introduce an efficient implementation of theWeisfeiler-Lehman
graph kernel [26] and use it to derive a topologically rich representation
of rumor cascades on Twitter. Embedded cascades are
then forwarded to a classifier that learns a relation between the
embedding space and a binary label, namely rumor veracity. Ultimately,
this technique embodies a model that can make accurate
predictions about the veracity of a rumor solely on the basis of its
sanitized cascade.
Before proceeding, it is important to stress what this work does
not intend to contribute. The model that we propose does not intend
to monitor or detect fake news or to outperform benchmarks on
misinformation classification. Methods for those tasks should be
designed to utilize every data source available, including the rich
content-based features that others have shown convincingly to be
predictive of veracity— the very same information that we remove
via sanitization. Indeed, thiswork does not even necessarily concern
fake news: we study rumors, and more specifically, rumors that
have been determined to be worthy of investigation and publication
by fact-checking websites. 
Fundamentally, this paper explores an unstudied modality of
prediction in which only the broad pattern of information diffusion
is available to a model."""
GML_metadata = {"name": "Determining Rumor Veracity on Twitter by Diffusion Pattern Alone", "type": "text"}