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

## TF-IDF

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

## Neural training

Frozen all-MiniLM-L6-v2 encodes lowercased alphabetic tokens without stemming or stop-word removal. The matrix is (900, 384). Full-batch training uses 384 → 96 → ReLU → dropout 0.25 → 6 raw logits, integer class indices, cross-entropy and AdamW (learning rate 0.005, weight decay 0.01). Dropout discourages reliance on any single hidden unit and weight decay constrains growing weights on repeated templates. Seed 42, CPU, 100 epochs.

| epoch   | training loss   |
|:--------|:----------------|
| 10      | 1.2025197       |
| 20      | 0.4218453       |
| 30      | 0.1790410       |
| 40      | 0.0940140       |
| 50      | 0.0667971       |
| 60      | 0.0426043       |
| 70      | 0.0405388       |
| 80      | 0.0299515       |
| 90      | 0.0254492       |
| 100     | 0.0243787       |

Loss moves from 1.202520 at epoch 10 to 0.024379 at epoch 100 as the model fits the training templates. Evaluation with dropout disabled and no gradients gives training macro-F1 0.99861 and test macro-F1 0.98342, a gap of 0.01519 compatible with some overfitting despite regularisation. Similar templates on both sides may hide much worse performance on unfamiliar language.

## MiniLM MLP

| category              | precision   | recall   | f1-score   | support   |
|:----------------------|:------------|:---------|:-----------|:----------|
| app_or_account        | 0.93750     | 1.00000  | 0.96774    | 30        |
| food_quality          | 1.00000     | 0.96667  | 0.98305    | 30        |
| late_delivery         | 1.00000     | 0.96667  | 0.98305    | 30        |
| payment_failure       | 1.00000     | 1.00000  | 1.00000    | 30        |
| refund_status         | 0.96667     | 0.96667  | 0.96667    | 30        |
| wrong_or_missing_item | 1.00000     | 1.00000  | 1.00000    | 30        |
| macro avg             | 0.98403     | 0.98333  | 0.98342    | 180       |

Rows are true categories and columns are predicted queues.

| true / predicted      | app_or_account   | food_quality   | late_delivery   | payment_failure   | refund_status   | wrong_or_missing_item   |
|:----------------------|:-----------------|:---------------|:----------------|:------------------|:----------------|:------------------------|
| app_or_account        | 30               | 0              | 0               | 0                 | 0               | 0                       |
| food_quality          | 0                | 29             | 0               | 0                 | 1               | 0                       |
| late_delivery         | 1                | 0              | 29              | 0                 | 0               | 0                       |
| payment_failure       | 0                | 0              | 0               | 30                | 0               | 0                       |
| refund_status         | 1                | 0              | 0               | 0                 | 29              | 0                       |
| wrong_or_missing_item | 0                | 0              | 0               | 0                 | 0               | 30                      |

## Routing choice

| F1                    | TF-IDF   | MiniLM MLP   |
|:----------------------|:---------|:-------------|
| app_or_account        | 0.91803  | 0.96774      |
| food_quality          | 0.96552  | 0.98305      |
| late_delivery         | 0.95082  | 0.98305      |
| payment_failure       | 0.96774  | 1.00000      |
| refund_status         | 0.94737  | 0.96667      |
| wrong_or_missing_item | 0.95082  | 1.00000      |
| macro avg             | 0.95005  | 0.98342      |

Select **MiniLM MLP** by higher macro-F1, giving equal weight to each queue. This choice uses the held-out results as the brief specifies, so its evaluation is optimistic and should be repeated on independent traffic. Confidence is a model probability and has not been calibrated.

## Distinct test mistakes, starting with the selected route

| model      | ID    | ticket                                                                                                                                                       | true          | predicted             | likely cause                                                                                                          |
|:-----------|:------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------|:----------------------|:----------------------------------------------------------------------------------------------------------------------|
| MiniLM MLP | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account        | The extra clause “the app crashes every time i open the cart” competes with the first complaint.                      |
| MiniLM MLP | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality  | refund_status         | The extra clause “i was promised a refund but nothing has come back to my account” competes with the first complaint. |
| MiniLM MLP | T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery | app_or_account        | The extra clause “the promo code field does not load and the screen goes blank” competes with the first complaint.    |
| TF-IDF     | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status | wrong_or_missing_item | The extra clause “they packed the wrong item and forgot the extra side” competes with the first complaint.            |
| TF-IDF     | T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status | payment_failure       | The extra clause “transaction declined error but balance reduced” competes with the first complaint.                  |
