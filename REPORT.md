# Findings

The Full DistilBERT was the winning method. At 300 training examples, its mean validation accuracy was 89.03% (87.92–91.25% across three seeds), compared with 85.69% (83.33–87.08%) for TF-IDF, the strongest baseline. I used 300 examples and seed 7. Full DistilBERT achieved 87.92% accuracy and 0.8783 macro F1, while TF-IDF achieved 85.83% accuracy and 0.8535 macro F1. The majority baseline achieved 29.17% accuracy and 0.1129 macro F1, respectively.

## Result

```text
size,seed,method,accuracy,macro_f1
50,7,majority,0.2875,0.11165048543689321
50,7,tfidf,0.6291666666666667,0.613049225859097
50,7,head,0.49166666666666664,0.37585188377871304
50,7,full,0.35833333333333334,0.23960768727204712
50,21,majority,0.2875,0.11165048543689321
50,21,tfidf,0.65,0.6468156062193805
50,21,head,0.5916666666666667,0.5014793023656239
50,21,full,0.4875,0.37717067267485904
50,42,majority,0.2875,0.11165048543689321
50,42,tfidf,0.7166666666666667,0.7130276321749822
50,42,head,0.49583333333333335,0.43789803213628187
50,42,full,0.5625,0.48041798110324463
100,7,majority,0.2875,0.11165048543689321
100,7,tfidf,0.7541666666666667,0.7501990953127929
100,7,head,0.7125,0.701957322595764
100,7,full,0.6083333333333333,0.5435269350099469
100,21,majority,0.2875,0.11165048543689321
100,21,tfidf,0.8041666666666667,0.8044079290558164
100,21,head,0.75,0.7402224511599511
100,21,full,0.7958333333333333,0.786925252327038
100,42,majority,0.2875,0.11165048543689321
100,42,tfidf,0.8458333333333333,0.8459922651709963
100,42,head,0.5875,0.5347264437689969
100,42,full,0.8,0.7951384741457257
300,7,majority,0.2875,0.11165048543689321
300,7,tfidf,0.8708333333333333,0.8715832257072711
300,7,head,0.7666666666666667,0.7621842704786763
300,7,full,0.8791666666666667,0.8776489256800988
300,21,majority,0.2875,0.11165048543689321
300,21,tfidf,0.8333333333333334,0.8349245206342393
300,21,head,0.8,0.7961093072235542
300,21,full,0.8791666666666667,0.8809251389555929
300,42,majority,0.2875,0.11165048543689321
300,42,tfidf,0.8666666666666667,0.8678478153071929
300,42,head,0.8125,0.8148122374651281
300,42,full,0.9125,0.9161038961038961

```

## Where training helped
The learning curve shows that TF-IDF led at 50 and 100 examples. At 50, mean accuracy was 66.53% for TF-IDF, 52.64% for frozen-head training and 46.94% for full fine-tuning. The two DistilBERT ranges overlapped, but neither overlapped TF-IDF. At 100, TF-IDF scored 80.14%, full fine-tuning 73.47% and frozen-head training 68.33%. Full fine-tuning overlapped both alternatives, while their ranges did not overlap each other. At 300, full fine-tuning led TF-IDF and frozen-head training (79.31%), with no overlap between their ranges. Majority validation accuracy remained 28.75% throughout.

## Why
Full fine-tuning became more consistent with more examples: its seed range narrowed from 20.42 percentage points at 50 examples to 3.33 at 300. At 300, mean logged loss decreased from 1.2211 to 0.3086 over three epochs, compared with 1.2172 to 0.6676 for frozen-head training. Repeated queue-specific words could explain TF-IDF's strength, while vague messages could cause routing errors. The confusion matrix shows 211 correct predictions out of 240, with station tickets frequently misclassified (14 of 66), including seven routed to bike_fault.

## New messages
On the 40-message holdout, full DistilBERT achieved 92.50% accuracy (37 correct; macro F1 0.9260), compared with TF-IDF's 75.00% (30 correct; macro F1 0.7465). TF-IDF's lower holdout score suggests generated wording may favour its performance, but full DistilBERT scored higher on the holdout than on the generated test set. Without reviewing the actual messages, wording bias cannot be established.

## Recommendation and limits
I recommend use of full DistilBERT for a controlled pilot at 300 examples, with TF-IDF as the simpler fallback when training resources are limited. Collect labelled real customer tickets, measure routing errors and compare latency and operating costs before deployment. Comparable real-world performance at lower cost would favour TF-IDF. 

## Limitations
Invented messages cannot establish real customer accuracy.
