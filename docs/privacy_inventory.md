# Privacy inventory

Classification: direct identifier, quasi-identifier, or non-identifying. Decision: prediction logs store none of these fields.

| File | Column/key | Classification | Decision | Reason |
|---|---|---|---|---|
| orders.csv | order_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| orders.csv | customer_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| orders.csv | restaurant_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| orders.csv | order_ts | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | city | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | items | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | order_value_inr | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | distance_km | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | prep_time_min | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | rider_load | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | weather | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | payment_mode | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| orders.csv | promo_used | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| orders.csv | delivery_time_min | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| orders.csv | cancelled | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| orders.csv | refund_issued | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| customers.csv | customer_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| customers.csv | city | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| customers.csv | monthly_orders | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| customers.csv | avg_order_value_inr | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| customers.csv | promo_share | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| customers.csv | late_night_share | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| restaurants.csv | restaurant_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| restaurants.csv | cuisine | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| restaurants.csv | rating | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| restaurants.csv | avg_prep_min | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| restaurants.csv | price_tier | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| interactions.csv | user_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| interactions.csv | restaurant_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| interactions.csv | rating | quasi-identifier | do not log | Attribute or combination can narrow or re-identify a row. |
| tickets.csv | ticket_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| tickets.csv | text | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| tickets.csv | category | non-identifying | do not log | Outcome, flag, or content field is unnecessary in prediction logs. |
| anomaly_truth.csv | order_id | direct identifier | do not log | Stable entity or record identifier can link records. |
| help_center.json | doc_id | direct identifier | do not log | Stable document or question identifier. |
| help_center.json | text | quasi-identifier | do not log | Free text may contain identifying details. |
| golden_set.json | expected_doc_id | non-identifying | do not log | Metadata or label without identity. |
| golden_set.json | question | quasi-identifier | do not log | Free text may contain identifying details. |
| oos_questions.json | question | quasi-identifier | do not log | Free text may contain identifying details. |
| oos_questions.json | question_id | direct identifier | do not log | Stable document or question identifier. |
| oos_questions.json | type | non-identifying | do not log | Metadata or label without identity. |

Pseudonymisation replaces an identifier with a consistent protected token while retaining a controlled re-linking possibility. Anonymisation irreversibly removes the ability to link data back to an individual. Prediction logs use neither: they omit identifiers and raw request fields entirely.
