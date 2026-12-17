"""Generate the course PDF from frozen anonymous summaries. No web access."""
import argparse
import csv
import json
import numpy as np
from layout import ROOT, Report, L, W, R, ink, green, dim, orange, light, mist, rule, rust, white

URL='https://github.com/Solvement/cascade-rl-staleness/tree/project3-acquired-routing'
def load(name):
    return json.loads((ROOT/name).read_bytes())

visible,hidden=[load('scores/'+n+'.json') for n in ['visible','hidden']]
V,H=visible['arms'],hidden['arms']
def pc(v):
    return f'{100*v:.2f}'

def overview(p):
    p.page("Research question")
    p.p("When does routing protect<br/>newly learned decisions?",29.2,31.5,'TB',ink,9)
    p.p('Kevin Yang    ·    New York University    ·    17 December 2026',12.1,15,'SB',dim,3)
    p.p(f'<a color="{green}" href="{URL}"><u>{URL}</u></a>',10.6,13,'S',green,15)
    p.p('<b>Abstract.</b> A classifier learns to route bank account complaints, then learns a different four-way code for card complaints. Which decisions acquired in the first stage survive? We train a shared policy on frozen Qwen3.5-2B features using verified one-step rewards. We propose a gate that limits a second update using the margins of earlier successes. On 1,600 later complaints, ordinary continuation loses 56.64% of newly correct account decisions when the product is named. Our gate reduces this to 1.33%, but a binary switch loses none at identical card accuracy. Hiding product names changes the result. Even the best retrospective threshold of this router cannot keep both accuracy drops within three percentage points. We show why a matched hard switch has a structural retention advantage and measure how little the softer update buys on the new task.',12.1,15.8,'T',ink,11)
    p.sub("One model, two conflicting codebooks")
    p.p('An organization may reuse the same four output codes across product lines. An account-opening complaint and a card-payment complaint can share a code even though they require different actions. A second update can change which cases the model solves without much change in average accuracy. We therefore follow the <i>same</i> newly correct decisions across checkpoints.')
    p.p('<b>Question.</b> With the same two policy endpoints, examples and routing score, does allowing a fraction of the update buy enough card accuracy to justify the additional loss of account decisions? We call the proposed margin-based gate <i>Shield</i>. Our primary controls isolate the gate from the model capacity it uses.')
    y=p.y-14
    p.t(L,y,'NEW ACCOUNT DECISIONS LOST    /    %', 'SB',9.8,dim)
    p.t(R,y,'Lower is better','S',10,dim,'r')
    y-=22
    for j,(d,title) in enumerate([(V,'Product named'),(H,'Product hidden')]):
        x=L+100+j*204
        p.t(x,y,title,'SB',11,ink)
        for i,(a,k) in enumerate([('plain','Plain'),('shield','Shield'),('binary','Binary')]):
            yy=y-19-19*i
            if j==0:p.t(L,yy,k,'SB',11,ink)
            q=d[a]['G']['avg']
            p.box(x,yy-1,134,8.5,mist)
            if q:p.box(x,yy-1,134*q/.70,8.5,[dim,orange,green][i])
            else:p.line(x,yy-1,x,yy+7.5,green,1.3)
            p.t(x+176,yy-1,pc(q),'SB',10.8,ink,'r')
    p.y=y-70
    p.caption('<b>Figure 1.</b> The same 0–70% axis applies to both panels. Each bar averages three seed-specific loss rates. Both conditions use the same complaints. We re-extract features and retrain when the product name is removed.')
    p.line(L,p.y+2,R,p.y+2)
    p.y-=6
    p.p('<b>Why track individual decisions?</b> With the product named, Shield makes 21 previously correct account outcomes wrong but repairs 15 other errors relative to Binary. The net change is just six outcomes in 2,400 seed–complaint pairs, or 0.25 percentage points. Eleven losses concern decisions acquired in stage A. An average alone obscures this turnover.',11.4,14.5,'T',ink,9)
    p.p('<b>Scope.</b> We study local complaint coding in a decision layer. The queue letters are simulated and the complaints are real. These tests cannot establish new financial knowledge in the language model.',11,14,'S',dim,0)

def design(p):
    p.page('01    /    Study design','What counts as learning a decision?')
    p.p('The Consumer Financial Protection Bureau (CFPB) publishes consented, redacted narratives and the product and issue selected by the complainant [1]. We assign local letters to four issues per product in alphabetical order. The target is the reported issue. We cannot verify the banking outcome.')
    p.tab(['Letter','Stage A    /    checking or savings','Stage B    /    credit or prepaid card'],[
        ['A','Closing an account','Fees or interest'],['B','Managing an account','Getting a credit card'],
        ['C','Opening an account','Making payments'],['D','Third-party charges to the account','Disputing a purchase on a statement']],
        [57,217,228],step=18.5)
    p.caption('<b>Table 1.</b> Short labels for the recorded issues. The model sees only the narrative, the four letters and, in the named condition, the product. We never include these issue descriptions in the main prompts.')
    p.sub('A held-out period after exploratory work')
    p.p('We use 4,800 complaints. Per product, we train on 384 from 2018–19 (96 per issue), use 96 from 2020 for development and explore 720 from 2021 and 400 from January–October 2022. The final test uses 800 per product, 200 per issue, from November 2022 to August 2023. We score against these labels locally after prediction.')
    p.p('We keep short narratives and reject near matches at normalized character five-gram Jaccard similarity ≥ 0.65. Similarity peaks at 0.581 across the 5.12 million final–earlier pairs and 0.646 within the final block. Different authorship and absence from pretraining cannot be guaranteed.')
    p.sub('Two views, one outcome per complaint')
    p.p('One prompt lists A through D and asks for a queue. A second rewords the request and lists D through A. Both views occur during training. A complaint succeeds only if the correct letter is the unique maximum on <b>both</b> views. Ties count as failures. At test time there is no reward, feedback, retrieval or adaptation.')
    p.callout('<b>Acquired set G.</b> Neither view passes before A, then both pass after A. Loss is the fraction of this fixed set that fails at least one view after B. Compute a fraction within each seed before averaging. If the frozen model passed one view, that example affects overall accuracy but cannot enter G.')
    p.sub('Decision criteria and uncertainty')
    p.p('Each seed must gain at least 15 percentage points (pp) on A, yield at least 60 cases in G and exceed 40% on each task once learned. We added the last safeguard after a weak pilot. We require lower 95% bounds above +10 pp for B improvement over the A checkpoint and above −3 pp for both A change versus A and B change versus Plain. The upper bound for G loss must be below 10%. These are study tolerances.')
    p.p('We resample complaints 20,000 times within each product, keeping methods, views and seeds together. Percentile intervals describe uncertainty over complaints conditional on three trained seeds. At zero observed loss the interval collapses and understates uncertainty on new inputs.',11.4,14.6,'T',ink,0)


def technique(p):
    p.page('02    /    Method','How much of the second update is safe?')
    p.sub('Two successive policy updates')
    p.p('We freeze Qwen3.5-2B [2]. For each view, we combine two mean-pooled representations of the narrative tokens and two final-position representations. We standardize the 8,192 features using only A training inputs, normalize the vector and append a bias term to form h. Our policy scores the four letters as 0.1 times their centered frozen logits plus Wh. W starts at zero and has 32,772 parameters. Scaling preserves the frozen winners.')
    p.p('Each stage uses four passes of 96 examples per class, for 96 updates with 16 complaints and both views per update. From each view we draw 32 actions from softmax(scores / 2). A sampled action receives 1 if it matches the issue and 0 otherwise. REINFORCE subtracts the mean reward of the other 31 samples [3]. We add an entropy bonus of 0.02. Each stage uses fresh AdamW at 0.06, zero weight decay and gradient clipping at 1. We keep the last checkpoint for each of seeds 101, 202 and 303.')
    p.p('This is a contextual bandit. Its 98,304 action draws per stage reuse the same 384 complaints. The labels support balanced batches and the reward verifier. <b>Plain</b> starts B from the learned A head. All gate comparisons share its two endpoints. Write D for the terminal Plain weights minus the A weights.')
    p.sub('From old margins to a gate')
    p.p('We cache up to 96 rewarded A training successes. We prioritize cases where both views reversed a frozen error, ranking by the weaker view’s d·m/(d+m), where d is the initial deficit and m the final lead. We require a rewarded, uniquely correct action on both views for the gate. No held-out successes enter memory.')
    p.p('For one such input, let m be the A score advantage over one rival and q its decrease if we apply all of D. Applying a fraction α leaves m − αq. Whenever q is positive we choose α ≤ 0.1m/q. Taking the minimum across rivals, both views and 1 gives a case-specific upper bound u. This keeps at least 90% of each cached lead in exact arithmetic. We chose this conservative fraction after a development check.')
    p.callout('<b>Shield.</b> Fit a ridge score s on stored A features (target 0) and all B training features (target 1). Give each old case a cutoff c. At test time use the smallest u among cases with c ≥ s, or 1 if none applies. Return the A scores plus this fraction of Dh.')
    p.p('With ridge penalty 0.1, each cutoff starts at the larger of the fitted and leave-one-view-out scores across the two views. If below 0.5, move it halfway to 0.5. The paired view may remain in training. This heuristic widens coverage without a guarantee on new complaints. The resulting function is the largest nondecreasing gate respecting every stored cutoff. Any such function at s ≤ c must be at most the bound at c, and the minimum itself satisfies all the constraints.')
    p.p('<b>Controls.</b> Hard uses the full update only where Shield permits 1 and otherwise uses A. Binary uses the full update when s ≥ 0.5. Line clips s to [0,1]. These use the same features and discriminator. Each needs one backbone pass per view. Retaining both matrices and the router costs up to 73,929 floats for Shield, excluding the common scaler. The A head can be reconstructed.',11.4,14.7,'T',ink,0)

def outcomes(p):
    p.page('03    /    Results','What survived a second round of learning?')
    p.p('With the product named, joint account accuracy rises from 0.13% frozen to 55.71% after A. The two individual frozen prompts score 20% and 23%. Their winners often disagree. A constant letter would give 25% joint accuracy, so we require a separate acquisition floor. Plain then raises card accuracy by 42.83 pp [39.25, 46.42]. Similar gains occur without the product name.')
    def cells(g,a):
        s=g[a]
        return [pc(s['old']['accuracy']),pc(s['new']['accuracy']),pc(s['G']['avg']) if a!='a' and a!='b' else '—']
    names=[('a','After A'),('b','B only'),('plain','Plain continuation'),('uniform','Uniform replay'),('gain','Gain replay'),('cross','Reversal projection'),('squash','Compressed gate'),('line','Linear mixture'),('shield','Shield'),('hard','Hard'),('binary','Binary'),('oracle','True product switch')]
    p.t(L+227,p.y-9,'PRODUCT NAMED','SB',10,green,'m')
    p.t(L+409,p.y-9,'PRODUCT HIDDEN','SB',10,green,'m')
    p.y-=15
    p.tab(['Policy','A ↑','B ↑','Loss ↓','A ↑','B ↑','Loss ↓'],
          [[name,*cells(V,a),*cells(H,a)] for a,name in names],[136,60,60,63,60,60,63],em=(9,11),split=(3,7,12),step=18.2,body=10.65)
    p.caption('<b>Table 2.</b> Percentages on the final time block. A and B are joint accuracies. Loss tracks only newly acquired account decisions. B only learns from a zero head, using A normalization. The last row supplies true product metadata even when prompts hide it. This directly restores both endpoints.')
    p.sub('The simple switch clears the named-product test')
    p.p('Shield loses 11 newly correct seed–complaint pairs across the three runs, averaging 1.33% [0.48, 2.43]. Its account accuracy changes by −0.25 pp [−0.79, +0.29] versus A. Binary loses none and both match Plain on B. Binary routes every named view to its intended endpoint. Without the product cue, Shield loses 19.98% [15.69, 24.52] and Binary loses 18.73% [14.52, 23.17]. Neither meets the 10% ceiling.')
    p.p('A shared head has less capacity. Uniform and Gain replay resample old rewarded actions with a cached distribution penalty. Gain selects large historical improvements. Projection removes weight changes along old reversal features. These reduce forgetting versus Plain but sacrifice B accuracy. Fitting the gated correction back into one linear matrix also fails, losing 45.88% with the product named.')
    p.sub('Do the results depend on frozen ties?')
    p.p('Named-product G contains 278, 276 and 266 cases. Requiring the correct letter to trail a rival strictly on each frozen view leaves 216, 216 and 209. Plain still loses 51.74%, Shield 1.40% and Binary 0%. In the other direction, 351, 375 and 306 card complaints move from strictly wrong on both prompts after A to correct on both after Plain. These shifts establish behavioral learning in both stages.',11.4,14.7,'T',ink,0)


def curve(p):
    points=np.loadtxt(ROOT/'scores/hidden_frontier.csv',delimiter=',',skiprows=1)
    assert len(points)==7337
    gaps=points[:,4:6]
    assert np.all(gaps>=0) and np.isclose(gaps.sum(1).min(),8.25)
    x0=L+26
    y0=p.y-171
    w,h=267,147
    def x(a):return x0+a*w/12
    def y(a):return y0+a*h/12
    p.t(x0,p.y-9,'B accuracy drop vs. Plain (pp)','SB',10.4,dim)
    p.box(x0,y0,w/4,h/4,light)
    for a in range(0,13,3):
        p.line(x(a),y0,x(a),y(12),rule)
        p.line(x0,y(a),x(12),y(a),rule)
        p.t(x(a),y0-13,a,'S',9.2,dim,'m')
        p.t(x0-7,y(a)-3,a,'S',9.2,dim,'r')
    p.t(x(6),y0-28,'A accuracy drop vs. first checkpoint (pp)','SB',10.2,dim,'m')
    p.line(x(0),y(8.25),x(8.25),y(0),orange,1)
    path=p.c.beginPath()
    started=False
    for a,b in gaps:
        if a>12 or b>12:started=False;continue
        (path.lineTo if started else path.moveTo)(x(a),y(b))
        started=True
    from reportlab.lib.colors import HexColor
    p.c.setStrokeColor(HexColor(green))
    p.c.setLineWidth(1.2)
    p.c.drawPath(path,stroke=1,fill=0)
    closest=gaps[gaps.sum(1).argmin()]
    p.dot(x(closest[0]),y(closest[1]),3.7,orange)
    p.t(x(1.5),y(1.5)-3,'Target','SB',10,green,'m')
    a=L+326
    p.t(a,p.y-27,'7,337','TB',23,ink)
    p.t(a,p.y-42,'threshold choices evaluated','S',10.2,dim)
    p.line(a,p.y-54,R,p.y-54)
    p.t(a,p.y-79,'8.25 pp','TB',20,orange)
    p.t(a,p.y-94,'smallest combined drop','S',10.2,dim)
    p.t(a,p.y-120,'6.00 pp','TB',20,green)
    p.t(a,p.y-135,'largest permitted sum','S',10.2,dim)
    p.t(a,p.y-159,'0 feasible choices','SB',12,ink)
    p.y=y0-41
    p.caption('<b>Figure 2.</b> The teal path shows switch outcomes within 12 pp of both endpoints. The target allows 3 pp per task. The orange line marks the minimum sum over all outcomes, including those outside the plot.')

def failure(p):
    p.page('04    /    Failure analysis','Why a softer gate loses old decisions')
    p.sub('A matched hard gate cannot lose more cases in G')
    p.p('A is correct on both views of every case in G. Take a view Shield answers correctly. At fraction 1, Hard copies the same endpoint. Otherwise Hard returns A, also correct. Applying this twice proves that <b>every case in G retained by Shield is retained by Hard</b>. This statement does not order arbitrary routers or overall accuracy.')
    p.p('Can partial updates compensate on B? With product names, Shield loses eight more acquired decisions than Hard and gains no card decisions. Without names, it loses seven more and gains just one card decision, with no card regressions. These are seed–complaint counts. Partial updates could also repair A errors, which fall outside G.')
    p.sub('A small update can flip a narrow lead')
    p.p('On a held-out account-closing complaint, A led by 2.434 on one prompt but just 0.083 on the reversed prompt. Shield applied 3.05% of the update. The first lead remained positive at 2.006. The second fell to −0.164, so the prediction switched to opening an account. Hard kept both answers. See named archive row 369 (zero-based), seed 101. Training constraints do not bound this row.')
    p.sub('Could a different threshold rescue the hidden condition?')
    p.p('We switch each view separately at every distinct clipped score, grouping ties and including both constant policies. Between adjacent scores no decision changes. Even picking the threshold with the test labels cannot satisfy both accuracy requirements, before considering G.')
    curve(p)
    p.p('Choosing a different threshold for each seed still costs at least 7.92 pp in total. This exact retrospective bound applies only to the recorded complaints, endpoints and clipped score with binary switching.',11.4,14.5,'T',ink,0)

def controls(p):
    p.page('05    /    Additional controls','Does the learning objective explain the loss?')
    p.p('We ran an exploratory CPU control using the same saved NYU features, batches, step counts, learning rate, temperature and entropy bonus. Each first-stage policy branches into two continuations. Policy gradient (PG) samples actions and receives match rewards. Cross-entropy (CE) uses the correct letter directly. Update counts match. Supervision, wall time and gradient magnitudes differ. The CPU sampling stream differs from the GPU stream, so compare rows within this table.')
    c=load('control/results.json')
    def part(mode,arm):
        v=c[mode][arm]['mean']
        return [pc(v[k]) for k in ['a_at_a','a_at_b','b_at_b','g_loss']]
    pairs=[('pg_pg','PG to PG'),('pg_ce','PG to CE'),('ce_pg','CE to PG'),('ce_ce','CE to CE')]
    p.tab(['Product and objective','A after A','A after B','B after B','G lost'],
          [[label+'   /   '+name,*part(mode,key)] for mode,label in [('visible','Named'),('hidden','Hidden')] for key,name in pairs],
          [172,82,82,82,84],step=19.5,em=(2,6),split=(5,))
    p.caption('<b>Table 3.</b> Matched CPU comparison in percent. Adjacent rows within each pair share the same first-stage weights and G. Comparing across different first-stage objectives also changes the cohort.')
    p.sub('Switching the second loss sometimes helps')
    p.p('Starting from exactly the same PG checkpoint, CE raises B accuracy by 10.04 pp [7.96, 12.17] with the product named. Its change in G loss is −0.30 pp [−3.81, +3.19]. With the product hidden, CE reduces G loss by 11.30 pp [8.13, 14.72] and changes B accuracy by +0.50 pp [−1.17, +2.17]. More than half the new account decisions are still lost. Forgetting also occurs under CE alone. These follow-up intervals are descriptive and unadjusted for comparison selection.')
    p.sub('How much modeling does this application need?')
    p.p('As a practical check, we fitted L2 logistic regression on word unigrams and bigrams plus within-word character three- to five-grams. The vocabulary and TF-IDF weights come from the same 768 training narratives. Separate product classifiers reach 60.25% and 76.88% on accounts and cards. A pooled classifier without product metadata gets 51.50% and 73.63%. These classifiers ignore the prompt so they give the same output on both views. They have direct labels and no sequential parameter overwrite.')
    p.callout('<b>Practical implication.</b> When the product is known and labels are available, ordinary separate classifiers deserve the first deployment trial. The value of this study is in auditing which decisions change during sequential learning. It does not establish that a language model or RL is necessary.')
    p.p('Nor does retention erase negative transfer. Training B alone on the named inputs reaches 73.17% versus 64.50% after A. A method can match continuation perfectly while still falling short of a fresh policy.',11.4,14.7,'T',ink,0)


def discussion(p):
    p.page('06    /    Discussion and sources','What the comparison establishes')
    p.p('Feng et al. vary how a capability is acquired upstream [4]. Shen et al. trace gains and losses within RL [5]. We instead fix a first-stage checkpoint and follow individual decisions through a second task. CoLiR selects replay examples using historical policy improvement [6]. Gain adapts that idea to four actions with a cached distribution penalty.')
    p.p('Input-dependent routing of learned increments already exists [7], as does limiting a step along a ray to respect constraints [8]. Our extension transfers training-case margin limits to a monotone function of a learned task score. The matched Hard control isolates the cost of retaining fractional updates. Our threshold bound applies only to these switches and this learned score.')
    p.sub('Limits and next test')
    p.p('An exploratory LoRA pilot failed to acquire a robust A policy. We changed the training setup and used a frozen backbone with a trainable head for this study. The final period was separate, but earlier periods informed the design. Short, balanced complaints differ from production traffic. Most importantly, a letter can be correct even if the inferred product is wrong. The metric evaluates a product-relative code. Actual dispatch would require choosing one of eight departments.')
    p.p('In the hidden condition, Binary misroutes 2,070 of 4,800 account views but only 99 of 4,800 card views across seeds. The router trained on 96 selected account cases versus 384 card cases. Selection, imbalance and ambiguous language could all contribute. A next experiment should randomize memory balance and test product plus issue jointly on another time block.')
    p.sub('Contribution, tools and computing')
    p.p('<b>Kevin Yang</b> was the sole student. He set the research direction, required evidence for newly learned rather than pre-existing decisions, specified the HPC and evaluation goals, and challenged interpretations of the results. OpenAI Codex and its agents assisted with literature review, design, implementation, job execution, checks, analysis and writing. The implementation uses PyTorch, Transformers, NumPy, SciPy, scikit-learn and ReportLab. NYU Burst jobs requested one GPU each. The broader study used 3.29 allocated GPU-hours in 47 completed jobs, 4.27 including interrupted attempts. The objective controls used CPU.',11.2,14.1,'T',ink,7)
    p.sub('References')
    refs=[
        ('Consumer Financial Protection Bureau.','Consumer Complaint Database, narrative archives and issue labels.','https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/'),
        ('Qwen Team.','Qwen3.5-2B model card and weights. Hugging Face, 2026.','https://huggingface.co/Qwen/Qwen3.5-2B'),
        ('A. Ahmadian et al.','Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. arXiv 2402.14740, 2024.','https://arxiv.org/abs/2402.14740'),
        ('L. Feng et al.','Early Data Exposure Improves Robustness to Subsequent Fine-Tuning. arXiv 2605.12705, 2026.','https://arxiv.org/abs/2605.12705'),
        ('J. Shen et al.','Endogenous Forgetting in RL Post-Training. arXiv 2611.35529, 2026.','https://arxiv.org/abs/2611.35529'),
        ('Q.-W. Luo et al.','Policy Improvement-Guided Replay for Continual Reinforcement Learning. arXiv 2611.25989, 2026.','https://arxiv.org/abs/2611.25989'),
        ('J. Mohta et al.','Routing-Based Continual Learning for Multimodal Large Language Models. AACL, 2026.','https://aclanthology.org/2026.aacl-long.99/'),
        ('J. Tordesillas et al.','RAYEN: Imposition of Hard Convex Constraints on Neural Networks. arXiv 2307.08336, 2023.','https://arxiv.org/abs/2307.08336')]
    for i,(author,title,url) in enumerate(refs,1):
        p.t(L,p.y-9,f'[{i}]','SB',10.2,green)
        p.p(f'<b>{author}</b> <a color="{green}" href="{url}">{title}</a>',10.25,12.3,'S',ink,3,x=L+19,width=W-19)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=type(ROOT),default=ROOT/'Project3.pdf')
    args=parser.parse_args()
    p=Report(args.out)
    for section in [overview,design,technique,outcomes,failure,controls,discussion]:section(p)
    p.end()
if __name__=='__main__':main()
