# SQL libraries
from pyspark.sql.functions import lit
# ML libraries
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder


class RecommendationModel:

  def __init__(self, df_param, features:list, objective:str):

    self.data = df_param
    self.features_atribute = features
    self.objective_atribute = objective

    self.train, self.test = self.split_data()

  def split_data(self):
    """
    Split the data in 80% for training and 20% for testing for the features and objective
    """
    return self.data.select(self.features_atribute + [self.objective_atribute]).randomSplit([0.8, 0.2])

  def build_recommendation_model(self, userCol: str, itemCol: str, ratingCol: str):

    # Initialize the recommendation Model
    als = ALS(userCol=userCol, itemCol=itemCol, ratingCol=ratingCol, coldStartStrategy="drop", seed=84943, nonnegative=True) # coldStartStrategy="drop" -> User predictions or items with insufficient data will be removed

    # Set considered parameter grid
    paramGrid = ParamGridBuilder().addGrid(als.regParam, [0.1, 0.05, 0.01]).addGrid(als.rank, [4, 8, 12]).build()
    # Set evaluator
    modelEvaluator = RegressionEvaluator(metricName="rmse", labelCol=ratingCol, predictionCol="prediction")

    # Set cross validator instance
    crossval = CrossValidator(estimator=als,
                              estimatorParamMaps=paramGrid,
                              evaluator=modelEvaluator,
                              numFolds=10)

    return crossval

  def train_recommendation_model(self, userCol: str, itemCol: str, ratingCol: str):
    
    crossval = self.build_recommendation_model(userCol, itemCol, ratingCol)
    cvModel = crossval.fit(self.train)
    return  cvModel.bestModel

  def performance_evaluation(self, sdf_with_predictions):

    # Model evaluation in test - ratings regression evaluation
    print("Model evaluation on test data:")
    sdf_with_predictions = sdf_with_predictions.na.drop()
    # RMSE
    rmse_evaluator = RegressionEvaluator(metricName="rmse", labelCol=self.objective_atribute, predictionCol="prediction")
    rmse = rmse_evaluator.evaluate(sdf_with_predictions)
    print("Root-mean-square error (RMSE) = " + str(rmse))
    # MSE
    mse_evaluator = RegressionEvaluator(metricName="mse", labelCol=self.objective_atribute, predictionCol="prediction")
    mse = mse_evaluator.evaluate(sdf_with_predictions)
    print("Mean-square error (MSE) = " + str(mse))
    # R2
    r2_evaluator = RegressionEvaluator(metricName="r2", labelCol=self.objective_atribute, predictionCol="prediction")
    r2 = r2_evaluator.evaluate(sdf_with_predictions)
    print("r² metric = " + str(r2))
    # MAE
    mae_evaluator = RegressionEvaluator(metricName="mae", labelCol=self.objective_atribute, predictionCol="prediction")
    mae = mae_evaluator.evaluate(sdf_with_predictions)
    print("Mean Absolute Error (MAE) = " + str(mae))

    return [rmse, mse, r2, mae]
  


  def kfold_test_eval(self, userCol_param: str, itemCol_param: str, ratingCol_param: str, Kfolds=5):
    """
    Provided performs k-fold cross-validation on a dataset for a recommendation system using the ALS algorithm

    Parameters:
    sdf: spark data frame to process
    kFolds: (optional, default 5): The number of folds to use for the cross-validation (how many times the dataset will be split into training and testing sets).
    """

    # Initialize lists to store evaluation metrics for each fold
    rmse_evaluations = []
    mse_evaluations = []
    r2_evaluations = []
    mae_evaluations = []

    # Obtain best model from train_recommendation_model method
    best_model = self.train_recommendation_model(userCol_param, itemCol_param, ratingCol_param)
    max_iter = best_model._java_obj.parent().getMaxIter()
    reg_param = best_model._java_obj.parent().getRegParam()
    rank = best_model.rank

    # Iterate over each fold for cross-validation
    for k in range(0, Kfolds):
        (train, test) = self.split_data()#sdf.randomSplit([0.8, 0.2])

        # Configure the ALS model with specified parameters
        tunned_als = ALS(userCol=userCol_param, itemCol=itemCol_param, ratingCol=ratingCol_param, coldStartStrategy="drop", maxIter=max_iter, regParam=reg_param, rank=rank)
        model = tunned_als.fit(train)
        predictions = model.transform(test)
        print("Kfold: " + str(k + 1))
        k_test_eval = self.performance_evaluation(predictions)
        rmse_evaluations.append(k_test_eval[0])
        mse_evaluations.append(k_test_eval[1])
        r2_evaluations.append(k_test_eval[2])
        mae_evaluations.append(k_test_eval[3])

    average_rmse = sum(rmse_evaluations)/float(len(rmse_evaluations))
    average_mse = sum(mse_evaluations)/float(len(mse_evaluations))
    average_r2 = sum(r2_evaluations)/float(len(r2_evaluations))
    average_mae = sum(mae_evaluations)/float(len(mae_evaluations))

    return [average_rmse, average_mse, average_r2, average_mae]
  


  def recommendation_for_user_id(self, als_model, sdf, userId: int, userIdName: str, itemId: int, limit=10):
    """
    Generate and display recommendations for a specific user.

    Parameters:
    als_model: The trained ALS model.
    sdf : spark data frame to extract
    userId: The user ID for which recommendations are to be generated.
    limit: The number of recommendations to generate. Defaults to 10.
    """
    uid = int(userId)  #uid must be integer

    # prepare data from sdf input for prediction
    data = sdf.select(itemId).distinct().withColumn(userIdName, lit(uid)) # same userID is put to every itemID
    # contains only the interactions or reviews that the specific user has made
    rated_items = sdf.filter((userIdName == uid) & (sdf.rating.isNotNull())).select(itemId, userIdName)

    # generate predictions not including items already evaluated from user
    # als_model is a parameter !!!
    predictions = als_model.transform(data.subtract(rated_items)).dropna().orderBy("prediction", ascending=False).limit(limit) # predict over data set that excludes all items already valued by the user
    predictions = predictions.select(userIdName, itemId, "prediction")

    return(predictions)
  
  

  