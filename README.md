# Humber-AIGC5005_Lab09 - Lakeshore Ticket Sorter: fine-tuning against a baseline
Selected model: Full fine-tuned DistilBERT (300 training examples, seed 7)

## Space: 
None.
Fallback was used as I was required to pay for Hugging, and I am unable to pay for it at the moment.
I was unable to get the ZeroGPU to work with my newly registered account.

## What it does
It sorts bike support messages into four queues:
- account
- bike_fault
- billing
- station
The project compares traditional text classification with two DistilBERT training approaches to determine which method performs best with limited labelled data.

## How to run it
From the project root, create the environment, run the experiments, launch the local application and run the tests:

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python run_experiments.py
python app.py
python -m pytest
```

## Data and split
720 train, 240 validation, 240 test. 
Training: 720 - Source pool for training subsets
Validation: 240 - Compare methods and training sizes
Test: 240 - Final held-out evaluation
Own messages: 40 - Additional held-out evaluation

The original dataset contains 1,200 examples, with split seed 42. The comparison uses training sizes of 50, 100 and 300, and experiment seeds 7, 21 and 42. 
Four methods were evaluated for each combination, giving 36 validation runs. Both DistilBERT methods have three logged training epochs per run (54 epoch records in total).

## Methods
Most common label, TF-IDF, frozen head training and full DistilBERT training.

Most common label: Predicts the most common label.
TF-IDF: Traditional text classification using TF-IDF features.
frozen head training: Trains the classification head while keeping the DistilBERT body frozen.
full DistilBERT: training	Fine-tunes the full DistilBERT model.

## Results
Accuracy is the proportion of correctly classified messages. Macro F1 averages the F1 score of the four classes equally. 

The table reports accuracy means and observed minimum–maximum ranges across three seeds, plus mean macro F1, calculated from results.csv.
```text
| Training examples | Method | Mean accuracy | Accuracy range | Mean macro F1 |
| ---: | --- | ---: | ---: | ---: |
| 50 | majority | 28.75% | 28.75%–28.75% | 0.1117 |
| 50 | tfidf | 66.53% | 62.92%–71.67% | 0.6576 |
| 50 | head | 52.64% | 49.17%–59.17% | 0.4384 |
| 50 | full | 46.94% | 35.83%–56.25% | 0.3657 |
| 100 | majority | 28.75% | 28.75%–28.75% | 0.1117 |
| 100 | tfidf | 80.14% | 75.42%–84.58% | 0.8002 |
| 100 | head | 68.33% | 58.75%–75.00% | 0.6590 |
| 100 | full | 73.47% | 60.83%–80.00% | 0.7085 |
| 300 | majority | 28.75% | 28.75%–28.75% | 0.1117 |
| 300 | tfidf | 85.69% | 83.33%–87.08% | 0.8581 |
| 300 | head | 79.31% | 76.67%–81.25% | 0.7910 |
| 300 | full | 89.03% | 87.92%–91.25% | 0.8916 |


```
## Learning curve
![Validation Accuracy](reports/learning_curve.png)
TF-IDF leads at 50 and 100 training examples. Full fine-tuning leads at 300 examples with 89.03% mean validation accuracy, 3.33 percentage points above TF-IDF. Its observed seed range at 300 examples does not overlap the TF-IDF range. Frozen-head training improves with data but remains behind TF-IDF at each tested size. The shaded regions are observed seed ranges, not confidence intervals.

Mean logged loss across the three seeds at 300 training examples, from epochs.csv:
| Epoch | Frozen head | Full fine-tuning |
| ---: | ---: | ---: |
| 1 | 1.2172 | 1.2211 |
| 2 | 0.8283 | 0.5845 |
| 3 | 0.6676 | 0.3086 |



## Confusion matrix
![Confusion Matrix](reports/confusion_matrix.png)
The supplied matrix totals 240 examples and 211 correct classifications, matching the selected model's recorded test accuracy of 87.92%. Rows are true labels; columns are predicted labels.
| True queue | account | bike_fault | billing | station | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| account | 44 | 1 | 1 | 3 | 89.80% |
| bike_fault | 4 | 65 | 0 | 1 | 92.86% |
| billing | 2 | 0 | 50 | 3 | 90.91% |
| station | 5 | 7 | 2 | 52 | 78.79% |

## Evaluation
final.json identifies full as the winner and records full in the published_method field, with training size 300 and seed 7. That field identifies the selected publication method; it does not independently verify a public upload.

| Method | Test accuracy (240) | Test macro F1 | Own accuracy (40) | Own macro F1 |
| --- | ---: | ---: | ---: | ---: |
| majority | 29.17% | 0.1129 | 25.00% | 0.1000 |
| tfidf | 85.83% | 0.8535 | 75.00% | 0.7465 |
| full | 87.92% | 0.8783 | 92.50% | 0.9260 |

## My own 40 messages
text,label
My bank shows two withdrawals for one trip,billing
Where did my deposit go?,billing
The total is higher than the price on the screen,billing
Can you send an invoice for Tuesday?,billing
I paid with cash but the app says unpaid,billing
Need my mony back,billing
A fee appeared after my free trial ended,billing
The discount code did not lower the total,billing
Why is there a hold on my debit card?,billing
I cancelled the ride but still owe five dollars,billing
The chain jumped off halfway home,bike_fault
Front wheel wobbles badly,bike_fault
The handlebar twists when I turn,bike_fault
The bell is jammed,bike_fault
My saddle keeps sliding down,bike_fault
Rear tyre has no air,bike_fault
The gear lever will not move,bike_fault
The light on the bicycle is dead,bike_fault
The pedel snapped while I was riding,bike_fault
Something scrapes against the wheel whenever it spins,bike_fault
All parking slots by the library are occupied,station
Where can I leave the bicycle near the mall?,station
The kiosk screen is black,station
No bikes available at the park,station
The rack will not release the bicycle,station
The docking post by city hall flashes red,station
Can you add a pickup point near school?,station
The map shows a stop that has disappeared,station
The return stand is coverd in snow,station
I left the bicycle in slot nine but the terminal did not register it,station
I forgot the secret code for signing in,account
Please change the name on my membership,account
Cannot access my user page,account
The verification email never arrives,account
How can I close my membership?,account
My new phone number needs to be added,account
I am locked out after three attempts,account
The reset link has expired,account
My profle picture will not upload,account
I moved and need to update the address saved in my personal settings,account


## Tests
Run pytest and both Ruff checks.
```bash
python -m pytest
ruff check .
ruff format --check .
```

## Limitations
I do not have a Public Model and Space for the full hosting of this project.