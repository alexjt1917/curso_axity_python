# SQL libraries
from pyspark.sql import functions as F,DataFrame
from pyspark.sql.types import IntegerType, FloatType, DoubleType, StringType, BooleanType, ArrayType, LongType, StructType,MapType
from pyspark.sql.functions import col
import json

class StaticModel:

  def __init__(self, sdf):
    self.sdf = sdf
    self.spark_data_type = self.spark_data_type()

  def spark_data_type(self):

    numeric_cols = [field.name for field in self.sdf.schema.fields if isinstance(field.dataType, (IntegerType, FloatType, DoubleType,LongType))]
    categorical_cols = [field.name for field in self.sdf.schema.fields if isinstance(field.dataType, StringType)]
    boolean_cols = [field.name for field in self.sdf.schema.fields if isinstance(field.dataType, BooleanType)]
    array_cols = [field.name for field in self.sdf.schema.fields if isinstance(field.dataType, ArrayType)]
    struct_cols = [field.name for field in self.sdf.schema.fields if isinstance(field.dataType, StructType)]
    unknown_cols = [col for col in self.sdf.columns if col not in numeric_cols and col not in categorical_cols and col not in boolean_cols and col not in array_cols and col not in struct_cols]

    columns_types_dict = {
      "numeric_cols": numeric_cols,
      "categorical_cols": categorical_cols,
      "boolean_cols": boolean_cols,
      "array_cols": array_cols,
      "struct_cols": struct_cols,
      "unknown_cols": unknown_cols,

    }

    return columns_types_dict

  def count_nulls_and_null_strings(self, df, column_name, field_name=None):
      """
      Counts all null values and the strings 'NULL' or 'null' in a specific column or field of a Spark DataFrame.

      Parameters:
      - df: The Spark DataFrame in which to perform the search.
      - column_name: The name of the column where null values and 'NULL' or 'null' strings will be searched for.
      - field_name: Optional. The name of the field within a struct column to search. Default is None.

      Returns:
      - The number of null values and 'NULL' or 'null' strings found in the specified column or field.
      """

      # Check if the column is of StructType and the field_name is provided
      if field_name and isinstance(df.schema[column_name].dataType, StructType):
          full_field_name = f"{column_name}.{field_name}"
      else:
          full_field_name = column_name

      # Count nulls and 'NULL'/'null' strings in this column or field
      count = df.select(
          F.sum(
              F.when(F.col(full_field_name).isNull() |
                    (F.col(full_field_name) == 'NULL') |
                    (F.col(full_field_name) == 'null'), 1
              ).otherwise(0)
          ).alias('null_count')
      ).collect()[0]['null_count']

      return count
      

  def count_nulls_across_columns(self, df, exclude_columns=[]):
    """
    Counts all null values and the strings 'NULL' or 'null' across all columns or fields of a Spark DataFrame,
    excluding the specified columns.

    Parameters:
    - df: The Spark DataFrame in which to perform the search.
    - exclude_columns: List of column names to be excluded from the search.

    Returns:
    - A dictionary with column or field names as keys and the count of null values and 'NULL' or 'null' strings as values.
    """
    null_counts = {}

    for column in df.columns:
        if column not in exclude_columns:
            if isinstance(df.schema[column].dataType, StructType):
                for field in df.schema[column].dataType.fields:
                    if isinstance(field.dataType, StringType):  # Apply only if the field is of string type
                        full_field_name = f"{column}.{field.name}"
                        count = self.count_nulls_and_null_strings(df, column, field.name)
                        null_counts[full_field_name] = count
            else:
                count = self.count_nulls_and_null_strings(df, column)
                null_counts[column] = count

    return null_counts


  def expand_struct_column(self, df, struct_column_name):

    """
    Expands a struct type column in a Spark DataFrame, creating new columns
    for each of the fields within the struct.

    Parameters:
    - df: Spark DataFrame.
    - struct_column_name: Name of the struct type column to be expanded.

    Returns:
    - Spark DataFrame with the new columns added.
    """

    # verify if the column exists and its data type sruct
    if struct_column_name not in df.columns:
        raise ValueError(f"Column '{struct_column_name}' does not exist in the DataFrame.")
    if not isinstance(df.schema[struct_column_name].dataType, StructType):
        raise ValueError(f"La columna '{struct_column_name}' it is not of type struct.")

    # get names from fields within struct
    field_names = df.schema[struct_column_name].dataType.names

    # create new coumn for every field from sctruct data
    for field in field_names:
        # col function allows acces to fields inside struct data
        df = df.withColumn(field, col(f"{struct_column_name}.{field}"))

    return df


  def count_unique_categorical_values(self, df):
    """
    Counts the unique values of categorical columns in a Spark DataFrame.

    Args:
    df (pyspark.sql.dataframe.DataFrame): Spark DataFrame.

    Returns:
    dict: A dictionary with the names of the categorical columns as keys and the number of unique values as values.
    """
    # Create an empty dictionary to store the results
    results = {}

    # Iterate over the columns of the DataFrame
    for col_name in df.columns:
        # Check if the column is of StringType
        if isinstance(df.schema[col_name].dataType, StringType):
            # Count the unique values in the categorical column
            unique_count = df.select(col_name).distinct().count()
            results[col_name] = unique_count

    return results

  def show_unique_values_json(self, df, column_name):
    """
    Shows the unique values of a specific column in a Spark DataFrame and returns those values in JSON format.

    Args:
    df (pyspark.sql.dataframe.DataFrame): Spark DataFrame.
    column_name (str): Name of the column to get the unique values from.

    Returns:
    str: String in JSON format with the unique values of the specified column.
    """
    # Get the unique values of the column and collect them into a list
    unique_values = df.select(column_name).distinct().collect()

    # Convert the collected values into a Python list
    list_unique_values = [row[column_name] for row in unique_values]

    # Serialize the list of unique values into a JSON string
    json_unique_values = json.dumps(list_unique_values)

    return json_unique_values


  def find_similar_items_by_item_id(self, item_id: str, df: DataFrame, attributes: list, top_n: int,field_name_id: str) -> list:
      """
      Finds items similar to a specific item, based on given attributes.

      Parameters:
      - item_id (str):unique ID of the item for which to find similar items.
      - df (DataFrame): The Spark DataFrame containing item data.
      - attributes (list): A list of strings representing the names of the columns (attributes)
        in 'df' on which the search for similar items will be based.
      - top_n (int): The number of top similar items to return.

      Returns:
      - list: A list of the IDs of the found similar items, limited to the top_n items.
      """

      # Filter the DataFrame to get the specific item
      specific_item = df.filter(col(field_name_id) == item_id).limit(1)

      # Initialize a dictionary to hold the attribute values of the specific item
      item_attributes = {attribute: None for attribute in attributes}

      # Populate the dictionary with the values for each attribute of the specific item
      if specific_item.count() > 0:
          for attribute in attributes:
              value = specific_item.collect()[0][attribute]
              item_attributes[attribute] = value if value is not None else []

      # Build the filter condition dynamically based on the attributes of the specific item
      conditions = [col(field_name_id) != item_id]  # Ensure we don't include the specific item in the results
      for attribute, value in item_attributes.items():
          if value:  # Only add to conditions if the attribute has a value
              conditions.append(col(attribute) == value)

      # Apply the filter conditions to find similar items
      if len(conditions) > 1:
          condition = conditions[0]
          for additional_condition in conditions[1:]:
              condition = condition & additional_condition  # Use AND to ensure all attributes match
          similar_items = df.filter(condition)
      else:
          similar_items = df.filter(conditions[0])

      # Select the field_name_id and the attributes, ensuring no duplicates
      select_columns = [field_name_id] + attributes
      similar_items = similar_items.select(*select_columns).distinct()

      # Convert the resulting DataFrame to a Python List
      similar_items_list = [row[field_name_id] for row in similar_items.collect()]

      # Return the top_n items from the list
      return similar_items_list[:top_n]
  

  def show_unique_values_json(self, df, column_name):
    """
    Shows the unique values of a specific column in a Spark DataFrame and returns those values in JSON format.

    Args:
    df (pyspark.sql.dataframe.DataFrame): Spark DataFrame.
    column_name (str): Name of the column to get the unique values from.

    Returns:
    str: String in JSON format with the unique values of the specified column.
    """
    # Get the unique values of the column and collect them into a list
    unique_values = df.select(column_name).distinct().collect()

    # Convert the collected values into a Python list
    list_unique_values = [row[column_name] for row in unique_values]

    # Serialize the list of unique values into a JSON string
    json_unique_values = json.dumps(list_unique_values)

    return json_unique_values
    
  
  def join_and_select_columns(self, df1: DataFrame, df2: DataFrame, join_key: str, columns_to_display: list) -> DataFrame:
    # Perform the join using the provided key column.
    df_joined = df1.join(df2, df1[join_key] == df2[join_key], "inner")

    # Select the desired columns from the resulting DataFrame.
    # To avoid ambiguities when referencing columns is used selected_columns-> If a column name appears in both tables, the one from df1 is preferred.
    selected_columns = [df1[c] if c in df1.columns and c in df2.columns else c for c in columns_to_display]
    df_result = df_joined.select(*selected_columns)

    return df_result
