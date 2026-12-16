import logging

logger = logging.getLogger(__name__)


# Process the points data and return the result.
def process_points_data(data):
    # Validate the input data.
    if data is None:
        return None
    try:
        # Transform the points data.
        result = transform_points_data(data)
        logger.info("Processed points data successfully")
        return result
    except Exception as e:
        logger.error("Error processing points data: %s", e)
        raise


# Process the bounds data and return the result.
def process_bounds_data(data):
    # Validate the input data.
    if data is None:
        return None
    try:
        # Transform the bounds data.
        result = transform_bounds_data(data)
        logger.info("Processed bounds data successfully")
        return result
    except Exception as e:
        logger.error("Error processing bounds data: %s", e)
        raise


# Process the index data and return the result.
def process_index_data(data):
    # Validate the input data.
    if data is None:
        return None
    try:
        # Transform the index data.
        result = transform_index_data(data)
        logger.info("Processed index data successfully")
        return result
    except Exception as e:
        logger.error("Error processing index data: %s", e)
        raise
