-- Export all historical users, not the outcome-conditioned evaluation cohort.
SELECT user_id,rating_count FROM {feature_schema}.user_features ORDER BY user_id;
