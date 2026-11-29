CREATE VIEW historical_pairs AS
SELECT 'confirmatory_2022'::text AS split, user_id, movie_id
FROM {feature_schema}.history_ratings;
CREATE VIEW history_user_counts AS
SELECT 'confirmatory_2022'::text AS split, user_id, rating_count AS history_count
FROM {feature_schema}.user_features;

CREATE TABLE positive_truth AS
SELECT split, user_id, movie_id, rating, rating_timestamp, history_count
FROM label_events WHERE label_status='eligible_positive';
ALTER TABLE positive_truth ADD PRIMARY KEY (split, user_id, movie_id);

CREATE TABLE ranking_users AS
SELECT g.split, g.user_id, COUNT(*) AS positive_count,
       MAX(g.history_count) AS history_count,
       (SELECT COUNT(*) FROM candidate_catalog c WHERE c.split=g.split)
           - MAX(g.history_count) AS candidate_count
FROM positive_truth g GROUP BY g.split, g.user_id;
ALTER TABLE ranking_users ADD PRIMARY KEY (split, user_id);
