# 📩 SMS Spam Classifier

Classifies SMS messages as **spam** or **not spam** using TF-IDF features and scikit-learn,
with an interactive Streamlit demo and an adjustable spam threshold.

![demo](App_Screenshot.png)

## Dataset
[SMS Spam Collection (UCI)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection):
5,574 English SMS messages labelled ham (normal) or spam.

## Key findings (EDA)
- **Class balance:** 13.41% spam vs 86.59% ham, so the data is imbalanced. A model that always
  predicts "ham" would be ~87% accurate, so accuracy alone is misleading. I evaluate with
  **precision, recall and F1 for the spam class**, and use a stratified train/test split.
- **Message length:** spam averages **138.67 characters** vs **71.48** for ham, about twice as long.
- **Common spam words:** "free", "claim", "won", "£", "pounds". They are frequent in spam but rare
  in normal messages, which is exactly what TF-IDF gives a high weight to.

## Approach
1. Load the data and map labels to 0 (ham) and 1 (spam)
2. 80/20 stratified train/test split (`random_state=42`)
3. Pipeline: `TfidfVectorizer` (lowercase, English stop words) + classifier
4. Compare **Multinomial Naive Bayes** and **Logistic Regression**
5. Save the best pipeline by spam F1 and serve it in Streamlit

## Results (test set, 1,115 messages)
| Model | Precision (spam) | Recall (spam) | F1 (spam) |
|---|---|---|---|
| **Naive Bayes** ✅ | 1.00 | 0.78 | **0.875** |
| Logistic Regression | 1.00 | 0.76 | 0.862 |

Both models flagged **zero** real messages as spam, but missed about 22% of spam.
Accuracy is 97%, which hides the weaker spam recall, so F1 for spam is the main metric.

## What the model learned
Top 15 words pushing a message towards **spam** (Naive Bayes, log P(word|spam) − log P(word|ham)):

| Rank | Word | Score | | Rank | Word | Score |
|---|---|---|---|---|---|---|
| 1 | claim | 3.44 | | 9 | 1000 | 2.69 |
| 2 | prize | 3.24 | | 10 | cs | 2.69 |
| 3 | 150p | 2.97 | | 11 | 500 | 2.66 |
| 4 | www | 2.94 | | 12 | landline | 2.57 |
| 5 | uk | 2.84 | | 13 | 16 | 2.57 |
| 6 | tone | 2.81 | | 14 | service | 2.55 |
| 7 | 18 | 2.77 | | 15 | ringtone | 2.52 |
| 8 | guaranteed | 2.74 | | | | |

"claim" is about **31× more likely** in spam than in ham (e^3.44). The list is dominated by
2011 UK premium-SMS patterns: prize scams, paid services ("150p"), ringtones and age disclaimers.
This is why modern phishing spam ("account", "verify", "link") is harder for the model.

## Testing the demo
| Message | Spam probability | Result (threshold 0.5) |
|---|---|---|
| "Congratulations! You've won a £1000 prize…" | 91.9% | Spam ✅ |
| "FREE entry to win tickets! Text WIN to 80086" | 71.2% | Spam ✅ |
| "Hey, are we still meeting for lunch tomorrow?" | 0.2% | Not spam ✅ |
| "Can you send me the notes from class?" | 4.2% | Not spam ✅ |
| "URGENT: your account will be blocked, click the link to verify" | 46.4% | Not spam ❌ |

**Failure case:** the model misses modern phishing-style spam ("account", "verify", "link")
because the 2011 dataset is dominated by prize/ringtone spam (domain shift).
At threshold 0.3 the phishing message is correctly flagged, at the cost of possibly more
false alarms (precision-recall trade-off).

## How to run
```bash
git clone git@github.com:Suryansh-Uppal/week-01-spam-classifier.git
cd week-01-spam-classifier
py -3.11 -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```
Download the dataset from the link above and place `SMSSpamCollection` in `data/`, then run:
```bash
python src/train.py
streamlit run app.py
```

## Project structure
```
├── app.py                  # Streamlit demo
├── src/train.py            # training + evaluation
├── notebooks/01_explore.ipynb  # EDA
├── requirements.txt
└── README.md
```

## What I'd try next
- Add bigrams (`ngram_range=(1, 2)`) and `class_weight="balanced"` to improve spam recall
- Train on more recent spam/phishing data to fix the domain-shift problem
- Tune hyperparameters with cross-validation on the training set only
- ✅ Done: inspected the top spam words (see "What the model learned")

*Week 1 of my 12-week hands-on AI project series (#84DaysOfAI).*