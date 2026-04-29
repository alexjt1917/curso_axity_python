# Class for preproccessing the data

# SQL libraries
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.functions import col, udf
from pyspark.sql.types import IntegerType, FloatType, DoubleType, StringType, BooleanType, ArrayType, LongType, StructType, StructField
# PySpark ML libraries
from pyspark.ml.feature import StringIndexer, IndexToString

class PreProcess:

  def __init__(self, df_param):

    self.sdf = df_param
    self.columns_types_atribute = self.columns_types(self.sdf)

    self.indexer_models = {}

  def columns_types(self, sdf):

    numeric_cols = [field.name for field in sdf.schema.fields if isinstance(field.dataType, (IntegerType, FloatType, DoubleType,LongType))]
    categorical_cols = [field.name for field in sdf.schema.fields if isinstance(field.dataType, StringType)]
    boolean_cols = [field.name for field in sdf.schema.fields if isinstance(field.dataType, BooleanType)]
    array_cols = [field.name for field in sdf.schema.fields if isinstance(field.dataType, ArrayType)]
    struct_cols = [field.name for field in sdf.schema.fields if isinstance(field.dataType, StructType)]
    unknown_cols = [col for col in sdf.columns if col not in numeric_cols and col not in categorical_cols and col not in boolean_cols and col not in array_cols and col not in struct_cols]

    columns_types_dict = {
      "numeric_cols": numeric_cols,
      "categorical_cols": categorical_cols,
      "boolean_cols": boolean_cols,
      "array_cols": array_cols,
      "struct_cols": struct_cols,
      "unknown_cols": unknown_cols,

    }
    
    return columns_types_dict


  def string_index_columns(self, df: DataFrame, columns_to_string_index: list) -> DataFrame:
        
        """
         Indexes the specified columns of a DataFrame.

         :param df: Spark DataFrame to process.
         :param columns_to_string_index: List of tuples with the names of the columns to be indexed and the names of the new indexed columns.
         :return: DataFrame with the additional columns indexed.
        """
        for col_name, new_col_name in columns_to_string_index:
            indexer = StringIndexer(inputCol=col_name, outputCol=new_col_name).fit(df)
            df = indexer.transform(df)
            # Store model StringIndexerModel in dict for later use 
            self.indexer_models[new_col_name] = indexer
        return df
  
  def revert_string_index(self, df: DataFrame, columns_to_revert: list) -> DataFrame:
        
        """
         Apply inverse operation to revert the indexes to the original strings for the specified columns.

         :param df: Spark DataFrame to process.
         :param columns_to_revert: List of tuples with the names of the indexed columns and the names of the new columns of reverted strings.
         :return: DataFrame with the additional columns of strings reverted.
        """
        for indexed_col_name, reverted_col_name in columns_to_revert:
            # Get labels of the corresponding StringIndexerModel model
            labels = self.indexer_models[indexed_col_name].labels
            # Create and apply the IndexToString object
            converter = IndexToString(inputCol=indexed_col_name, outputCol=reverted_col_name, labels=labels)
            df = converter.transform(df)
        return df
  

  def revert_item_index_in_recommendations(self, df, recommendations_col='recommendations', item_index_col='productIndex'):
    # Get the StringIndexer model labels for asin/productIndex
    asin_labels = self.indexer_models[item_index_col].labels
    
   # Define a UDF to map product indices to asin
    def map_index_to_asin(recommendations):
        return [(asin_labels[index], score) for index, score in recommendations]
    
    map_index_to_asin_udf = udf(map_index_to_asin, ArrayType(StructType([
        StructField("asin", StringType(), nullable=False),
        StructField("score", FloatType(), nullable=False)
    ])))

    # Apply the UDF to the recommendations column to transform the indexes to asin
    
    df = df.withColumn(recommendations_col, map_index_to_asin_udf(col(recommendations_col)))
    return df


  def drop_null_values(self):

    # Copy of the dataframe
    df_copy = self.sdf.alias("df_copy")

    # Drop rows with any null values in any column
    df_no_null = df_copy.na.drop()

    return df_no_null

  def normalize_min_max_values(self, features_to_normalize: list,sdf):

    # Copy of the dataframe
    #df_copy = self.sdf.alias("df_copy")
    feature_scaled = []
    for feature in features_to_normalize:

      min_max_values = sdf.agg(F.min(feature).alias("min_" + feature),
                                  F.max(feature).alias("max_" + feature)).collect() #list type

      min_feature = min_max_values[0]["min_" + feature] # numeric value
      max_feature = min_max_values[0]["max_" + feature] # numeric value

      # Aplica la normalización.
      df_copy = sdf.withColumn(feature + "_normalized",
                                (F.col(feature) - min_feature) / (max_feature - min_feature))    
    return df_copy



