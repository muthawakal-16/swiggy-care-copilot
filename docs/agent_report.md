# Care agent evaluation

## Rules in priority order

| Condition | Action and response |
|---|---|
| Empty text or any malformed ORD reference | Decline politely with no order or policy tool call. |
| Explicit valid ID, independent of predicted class | Use the last reference. Call get_order_details first and stop immediately on an error. |
| Request to remember an earlier question | Use the top past vector match with its turn number as the first MEMORY chunk. |
| Request for name, city or last order | Read the key facts with defaults and put them first. |
| Late delivery or compensation follow-up with a known order | Resolve the ID from facts and follow the same order lookup rule. |
| Successful order lookup | Run check_delay_compensation and predict_refund_risk. Present P01 credit, never decide a refund. A separate non-delay policy topic also triggers search_policy and a sufficient policy takes priority. |
| Simple introduction | Save name and city and acknowledge via MEMORY. |
| Remaining question or complaint in any predicted queue | Use search_policy on the original text. Require the same minimum similarity as the policy assistant. |

A trace entry records the public rule label, action, input and observation. Classification is a perception step. The classifier never vetoes a valid order. Validation refusals bypass generation. For a valid request the first context line supplies the answer and the history contains facts, the recent view and two prior vector matches.

## One session

History counts whitespace-separated words in the prompt's buffer view before recording the current exchange. The cap is 150. Retrieval searches earlier user turns only. Turn 3 uses the last order, turn 11 reads durable facts and turn 12 uses vector recall. The underlying session still holds all 24 messages and 12 user vectors.

### Turn 1

**User** — Hi, I am Aarav from Pune.

**Answer** — Welcome, Aarav. I have your city as Pune. [MEMORY]

* Predicted queue late_delivery. Tools used — none.
* Source — key facts. History uses 0 words. Older entries dropped — no.
* Vector matches — none.

### Turn 2

**User** — My order ORD000266 was very late.

**Answer** — Order ORD000266 had a delay of 104 minutes (promised 30, actual 134). The wallet credit is INR 100. [P01]

* Predicted queue late_delivery. Tools used — get_order_details, check_delay_compensation, predict_refund_risk.
* Source — order tools. History uses 15 words. Older entries dropped — no.
* Vector matches — turn 1 (0.152351) “Hi, I am Aarav from Pune.”.

### Turn 3

**User** — Will I get any compensation for it?

**Answer** — Order ORD000266 had a delay of 104 minutes (promised 30, actual 134). The wallet credit is INR 100. [P01]

* Predicted queue refund_status. Tools used — get_order_details, check_delay_compensation, predict_refund_risk.
* Source — key facts + order tools. History uses 40 words. Older entries dropped — no.
* Vector matches — turn 2 (0.113161) “My order ORD000266 was very late.” / turn 1 (0.045136) “Hi, I am Aarav from Pune.”.

### Turn 4

**User** — Also what is the refund timeline for UPI?

**Answer** — Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

* Predicted queue refund_status. Tools used — search_policy.
* Source — policy. History uses 66 words. Older entries dropped — no.
* Vector matches — turn 2 (0.270697) “My order ORD000266 was very late.” / turn 3 (0.217788) “Will I get any compensation for it?”.

### Turn 5

**User** — Can I use two promo codes next time?

**Answer** — Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

* Predicted queue app_or_account. Tools used — search_policy.
* Source — policy. History uses 119 words. Older entries dropped — no.
* Vector matches — turn 2 (0.239860) “My order ORD000266 was very late.” / turn 3 (0.153262) “Will I get any compensation for it?”.

### Turn 6

**User** — How do I change my registered mobile number?

**Answer** — The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

* Predicted queue app_or_account. Tools used — search_policy.
* Source — policy. History uses 148 words. Older entries dropped — yes.
* Vector matches — turn 5 (0.220298) “Can I use two promo codes next time?” / turn 2 (0.134728) “My order ORD000266 was very late.”.

### Turn 7

**User** — Do Gold members get free delivery?

**Answer** — Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

* Predicted queue wrong_or_missing_item. Tools used — search_policy.
* Source — policy. History uses 149 words. Older entries dropped — yes.
* Vector matches — turn 2 (0.192119) “My order ORD000266 was very late.” / turn 3 (0.187873) “Will I get any compensation for it?”.

### Turn 8

**User** — The app freezes on the cart page.

**Answer** — For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

* Predicted queue app_or_account. Tools used — search_policy.
* Source — policy. History uses 115 words. Older entries dropped — yes.
* Vector matches — turn 2 (0.188172) “My order ORD000266 was very late.” / turn 7 (0.129605) “Do Gold members get free delivery?”.

### Turn 9

**User** — What is the cancellation fee after the restaurant accepts?

**Answer** — An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

* Predicted queue refund_status. Tools used — search_policy.
* Source — policy. History uses 148 words. Older entries dropped — yes.
* Vector matches — turn 4 (0.324125) “Also what is the refund timeline for UPI?” / turn 7 (0.306508) “Do Gold members get free delivery?”.

### Turn 10

**User** — Is Cash on Delivery allowed for a 2500 rupee order?

**Answer** — Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

* Predicted queue payment_failure. Tools used — search_policy.
* Source — policy. History uses 131 words. Older entries dropped — yes.
* Vector matches — turn 7 (0.419972) “Do Gold members get free delivery?” / turn 9 (0.230250) “What is the cancellation fee after the restaurant accepts?”.

### Turn 11

**User** — Remind me which order I complained about and what is my name?

**Answer** — Name: Aarav. City: Pune. Last order: ORD000266. [MEMORY]

* Predicted queue wrong_or_missing_item. Tools used — none.
* Source — key facts. History uses 134 words. Older entries dropped — yes.
* Vector matches — turn 2 (0.492157) “My order ORD000266 was very late.” / turn 3 (0.188000) “Will I get any compensation for it?”.

### Turn 12

**User** — What did I ask earlier about changing my number?

**Answer** — On turn 6 you asked “How do I change my registered mobile number?” [MEMORY]

* Predicted queue app_or_account. Tools used — none.
* Source — vector memory. History uses 147 words. Older entries dropped — yes.
* Vector matches — turn 6 (0.555209) “How do I change my registered mobile number?” / turn 11 (0.305899) “Remind me which order I complained about and what is my name?”.

## Independent scenarios

| #   | message                                         | tools in order                                                   | delay min   | credit INR   | answer                                                                                                                                                                                                                                                           | match   |
|:----|:------------------------------------------------|:-----------------------------------------------------------------|:------------|:-------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------|
| 1   | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104         | 100          | Order ORD000266 had a delay of 104 minutes (promised 30, actual 134). The wallet credit is INR 100. [P01]                                                                                                                                                        | True    |
| 2   | Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 58          | 50           | Order ORD000047 had a delay of 58 minutes (promised 41, actual 99). The wallet credit is INR 50. [P01]                                                                                                                                                           | True    |
| 3   | ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 30          | 50           | Order ORD000009 had a delay of 30 minutes (promised 37, actual 67). The wallet credit is INR 50. [P01]                                                                                                                                                           | True    |
| 4   | ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 29          | 0            | Order ORD000001 had a delay of 29 minutes (promised 31, actual 60). The wallet credit is INR 0. [P01]                                                                                                                                                            | True    |
| 5   | ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 8           | 0            | Order ORD000002 had a delay of 8 minutes (promised 29, actual 37). The wallet credit is INR 0. [P01]                                                                                                                                                             | True    |
| 6   | ORD999999 never reached me                      | get_order_details                                                | —           | —            | Sorry, order not found. Please check the six digits and try again.                                                                                                                                                                                               | True    |
| 7   | Where is ORD00026?                              | none                                                             | —           | —            | Please use ORD followed by exactly six digits for your order ID.                                                                                                                                                                                                 | True    |
| 8   | How long does a card refund take?               | search_policy                                                    | —           | —            | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True    |

## Validation responses

| input                      | tools             | reply                                                              |
|:---------------------------|:------------------|:-------------------------------------------------------------------|
| ORD999999 never reached me | get_order_details | Sorry, order not found. Please check the six digits and try again. |
| Where is ORD00026?         | none              | Please use ORD followed by exactly six digits for your order ID.   |
| three spaces               | none              | Please enter a message so I can help.                              |

## Why a single agent

1. One router can enforce ID validation before any lookup or decision.
2. Four read-only tools have a small enough interface to test exhaustively at the key boundaries.
3. A single session owns the last order and avoids conflicting copies of customer facts.
4. Synchronous local calls keep the sequence inspectable and avoid cross-service retries.
5. Separate agents would become useful if payments and logistics needed different access rights or service levels.
6. An intake agent could validate the request and pass only a verified order reference and intent to logistics.
7. Logistics could pass delay and entitlement to a policy agent, which would supply a cited rule.
8. A payments agent could take the verified reference and rule into a human approval queue with an audit ID.
