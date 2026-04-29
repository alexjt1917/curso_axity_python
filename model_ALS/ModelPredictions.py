from pyspark.sql.functions import col

class ModelPredictions:

  def __init__(self, model_param):
    self.model = model_param

  def recommendation_for_user_id(self, sdf, userIdName: str, userId: int, itemIdName: str, itemId: int, ratingName,limit=10):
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
    data = sdf.select(itemIdName).distinct().withColumn(userIdName, lit(uid)) # same userID is put to every itemID
    # contains only the interactions or reviews that the specific user has made
    rated_items = sdf.filter((col(userIdName) == uid) & (col(ratingName).isNotNull())).select(itemIdName, userIdName)

    # generate predictions not including items already evaluated from user
    # als_model is a parameter !!!
    predictions = self.model.transform(data.subtract(rated_items)).dropna().orderBy("prediction", ascending=False).limit(limit) # predict over data set that excludes all items already valued by the user
    predictions = predictions.select(userIdName, itemIdName, "prediction")

    return predictions

