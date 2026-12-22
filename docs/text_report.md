# Ticket routing

## Cleaning

| ticket_id   | ticket_text                                                                                                       | clean tokens                                                                                                    | preprocessed                                                             |
|:------------|:------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!!                             | i was promised a refund but nothing has come back to my account very disappointed                               | promis refund come account disappoint                                    |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                               | got paneer instead of chicken wrong item delivered this is urgent                                               | got paneer instead chicken wrong item deliv urgent                       |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                                                 | card was charged and the app says payment pending this is urgent                                                | card charg app say payment pend urgent                                   |
| T0033       | order delayed by almost an hour, nobody is updating me, thanks                                                    | order delayed by almost an hour nobody is updating me thanks                                                    | order delay hour updat thank                                             |
| T0390       | MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |

Porter stemming groups word variants cheaply without a dictionary download. Queue features can use a shared stem even if it is not a readable word. Examples from these tickets compared with normal English lemmas follow.

| Word | Porter | Lemma |
|---|---|---|
| delivery | deliveri | delivery |
| quality | qualiti | quality |
| received | receiv | receive |

## Corpus exploration

| representation   | vocabulary   | shape      | zero cells %   |
|:-----------------|:-------------|:-----------|:---------------|
| Bag of words     | 170          | (900, 170) | 96.12549       |
| TF-IDF           | 170          | (900, 170) | 96.12549       |

These descriptive matrices use all tickets. The classifier below fits a separate vectorizer on training text only.

### Manual weights for T0545

Preprocessed text is “promis refund come account disappoint”. For refund the count is 1 in 5 tokens. TF = 1/5 = 0.20000000. Document frequency = 129 of 900. IDF = ln(900/129) = 1.94258236. The product is **0.38851647**. This calculation uses natural logs without smoothing or vector normalization.

| top term   | manual TF-IDF   |
|:-----------|:----------------|
| come       | 0.71670379      |
| promis     | 0.56268214      |
| account    | 0.52254800      |
| disappoint | 0.50794298      |
| refund     | 0.38851647      |

## Class balance

| category              | tickets   |
|:----------------------|:----------|
| app_or_account        | 150       |
| food_quality          | 150       |
| late_delivery         | 150       |
| payment_failure       | 150       |
| refund_status         | 150       |
| wrong_or_missing_item | 150       |

The seeded stratified split holds out 180 tickets and trains on 720. It shares row indices across classifiers.

## TF-IDF + logistic regression

| category              | precision   | recall   | f1-score   | support   |
|:----------------------|:------------|:---------|:-----------|:----------|
| app_or_account        | 0.90323     | 0.93333  | 0.91803    | 30        |
| food_quality          | 1.00000     | 0.93333  | 0.96552    | 30        |
| late_delivery         | 0.93548     | 0.96667  | 0.95082    | 30        |
| payment_failure       | 0.93750     | 1.00000  | 0.96774    | 30        |
| refund_status         | 1.00000     | 0.90000  | 0.94737    | 30        |
| wrong_or_missing_item | 0.93548     | 0.96667  | 0.95082    | 30        |
| macro avg             | 0.95195     | 0.95000  | 0.95005    | 180       |

Rows are true categories and columns are predicted queues.

| true / predicted      | app_or_account   | food_quality   | late_delivery   | payment_failure   | refund_status   | wrong_or_missing_item   |
|:----------------------|:-----------------|:---------------|:----------------|:------------------|:----------------|:------------------------|
| app_or_account        | 28               | 0              | 1               | 1                 | 0               | 0                       |
| food_quality          | 1                | 28             | 0               | 0                 | 0               | 1                       |
| late_delivery         | 1                | 0              | 29              | 0                 | 0               | 0                       |
| payment_failure       | 0                | 0              | 0               | 30                | 0               | 0                       |
| refund_status         | 1                | 0              | 0               | 1                 | 27              | 1                       |
| wrong_or_missing_item | 0                | 0              | 1               | 0                 | 0               | 29                      |
