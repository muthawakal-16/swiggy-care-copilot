# Policy retrieval and grounding

## Two views of one handbook

There are **12 sections** and **15 fixed chunks** of at most 200 characters, including the handbook title. The following chunks start inside words. Each leading fragment loses information about the subject of a rule, and a threshold can be separated from its qualifying condition.

**F03**, offset 400

```text
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

**F04**, offset 600

```text
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

**F06**, offset 1000

```text
und of up to 100 percent of the affected item value and the restaurant is flagged for review.

## P05 - Failed Payments with Amount Deducted
If money is deducted but the order is not confirmed, the am
```

Both stores contain original text, character spans, IDs and 384-dimensional MiniLM vectors. Manual cosine divides the dot product by the product of magnitudes. Across 180 section–fixed pairs, the largest absolute difference against scikit-learn is **7.772e-16**, below 1e-6.

## Retrieval before the refusal rule

| method   | hit@1          | hit@3          |
|:---------|:---------------|:---------------|
| section  | 10/12 (83.33%) | 11/12 (91.67%) |
| fixed    | 10/12 (83.33%) | 11/12 (91.67%) |
| keyword  | 5/12 (41.67%)  | 8/12 (66.67%)  |

| #   | question                                                              | expected   | section   | fixed and overlaps   | keyword   |
|:----|:----------------------------------------------------------------------|:-----------|:----------|:---------------------|:----------|
| 1   | My food reached after an hour, do I get anything for the wait?        | P01        | P04       | F05 P03/P04          | P04       |
| 2   | How long until the money is back in my bank account after cancelling? | P02        | P02       | F03 P02              | P05       |
| 3   | They forgot to include my raita                                       | P03        | P03       | F04 P02/P03          | P01       |
| 4   | The biryani was stone cold and soggy when it arrived                  | P04        | P04       | F05 P03/P04          | P04       |
| 5   | Amount debited from my UPI but the order did not go through           | P05        | P05       | F06 P04/P05          | P02       |
| 6   | Can I pay by cash for a 3000 rupee order?                             | P06        | P06       | F08 P06/P07          | P01       |
| 7   | I changed my mind right after placing the order, any charge?          | P07        | P07       | F09 P07              | P07       |
| 8   | Can I use two coupons together?                                       | P08        | P08       | F10 P07/P08          | P01       |
| 9   | I got a new SIM and need to update my registered number               | P09        | P09       | F11 P08/P09          | P09       |
| 10  | The app freezes whenever I open the cart                              | P10        | P10       | F13 P10/P11          | P10       |
| 11  | Do Gold members pay delivery fee on small orders?                     | P11        | P11       | F08 P06/P07          | P11       |
| 12  | Nobody solved my issue for three days, who do I talk to?              | P12        | P03       | F15 P12              | P02       |

Each fixed hit requires a nonempty character intersection with the correct section. A mixed chunk may count even with incomplete evidence. The keyword score counts distinct shared lowercased words after English stop-word removal. Ties retain handbook order.

### Why first results differ

* Q1 fails for both embeddings. Food and hour point to P04's complaint window and the query leaves the promised ETA implicit.
* Q2 uses bank and money for what P02 calls an original payment method. Money also occurs in P05.
* Q3 describes a forgotten raita instead of a missing item.
* Q5 uses debited and did not go through for deducted and unconfirmed. UPI is prominent in P02.
* Q6 uses pay and rupee for paid and INR. Cash matches P06 but singular order misses orders, leaving a one-word tie with P01.
* Q8 uses coupons for promo codes. The keyword tie favours the first section.
* Q10 is retrieved correctly but freezes and freezing illustrate why a literal match can be fragile.
* Q11 fails with fixed spans. The cash and delivery wording of F08 competes with the membership benefit split across F13 and F14.
* Q12 misses in section retrieval. The generic word issue gives little evidence for escalation and three days does not explicitly mention the 48-hour trigger. The fixed tail isolates the unresolved-ticket language, while keyword matching takes days to refund timelines.

## Grounding check

| question                                                              | expected   | nearest   | cosine   | answer tag or refusal   | match   |
|:----------------------------------------------------------------------|:-----------|:----------|:---------|:------------------------|:--------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04       | 0.445999 | P04                     | False   |
| How long until the money is back in my bank account after cancelling? | P02        | P02       | 0.533959 | P02                     | True    |
| They forgot to include my raita                                       | P03        | P03       | 0.307988 | P03                     | True    |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04       | 0.276282 | P04                     | True    |
| Amount debited from my UPI but the order did not go through           | P05        | P05       | 0.519016 | P05                     | True    |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06       | 0.550656 | P06                     | True    |
| I changed my mind right after placing the order, any charge?          | P07        | P07       | 0.408788 | P07                     | True    |
| Can I use two coupons together?                                       | P08        | P08       | 0.424650 | P08                     | True    |
| I got a new SIM and need to update my registered number               | P09        | P09       | 0.490538 | P09                     | True    |
| The app freezes whenever I open the cart                              | P10        | P10       | 0.530621 | P10                     | True    |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11       | 0.662287 | P11                     | True    |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03       | 0.332236 | P03                     | False   |
| What is the capital of Australia?                                     | refuse     | P11       | 0.020693 | refuse                  | True    |
| Recommend a good laptop under 60000 rupees                            | refuse     | P10       | 0.138075 | refuse                  | True    |
| How do I invest in mutual funds?                                      | refuse     | P02       | 0.046191 | refuse                  | True    |

The largest outside score is 0.138075 and the lowest in-scope score is 0.276282. **MIN_SCORE = 0.20** sits in that gap. The same cutoff applies to all 15. Correct citations **10/12**, wrong in-scope refusals **0/12**, correct outside refusals **3/3**. Every refusal reads “No policy found for this question.” This small calibration set is also the evaluation set. The cutoff cannot establish general rejection performance or fix retrieval of the wrong policy.

## Why retrieve a changing policy

1. The handbook is a short source that care staff can inspect directly.
2. A change to the 30- or 60-minute delay boundary can be made in the source policy.
3. Rebuild the index, update the deterministic P01 tool and rerun its boundary tests together.
4. No language-model training is needed to quote revised wording.
5. A policy ID lets a reviewer trace an answer to a specific rule.
6. Stored evidence also makes it possible to reject weak matches explicitly.
7. Fine-tuned weights alone make stale policy facts harder to locate and replace.
8. A trained classifier is more suitable for refund risk because the target is an observed outcome associated with many numeric features.
