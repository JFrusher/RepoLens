import logging
import os

logger = logging.getLogger(__name__)


# Validate the item data before processing.
def validate_item_data(data):
    try:
        # Check that the data is not None.
        if data is None:
            return False
        # Check that the data has the required keys.
        if "id" not in data:
            return False
        return True
    except Exception as e:
        logger.error("Error validating item data: %s", e)
        raise


# Process the item data and return the result.
def process_item_data(data):
    # Validate the input data.
    if not validate_item_data(data):
        return None
    try:
        # Transform the item data.
        result = transform_item_data(data)
        logger.info("Processed item data successfully")
        return result
    except Exception as e:
        logger.error("Error processing item data: %s", e)
        raise


# Handle the item request and return the response.
def handle_item_request(request):
    # Validate the request.
    if request is None:
        return None
    try:
        # Extract the data from the request.
        data = request.get("data")
        result = process_item_data(data)
        logger.info("Handled item request successfully")
        return result
    except Exception as e:
        logger.error("Error handling item request: %s", e)
        raise


# Transform the item data.
def transform_item_data(data):
    try:
        # Copy the data to avoid mutating the input.
        result = dict(data)
        result["processed"] = True
        return result
    except Exception as e:
        logger.error("Error transforming item data: %s", e)
        raise


# Legacy formatter kept for compatibility.
def _format_item_response_legacy(response):
    return str(response)
