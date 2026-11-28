-- Fixed 2019 supervised labels: target zero means sampled unknown.
SELECT user_id,movie_id,target_label FROM {dataset_schema}.training_examples
ORDER BY user_id,movie_id;
