import os
import json
from datetime import datetime
from pymongo import MongoClient
from bson import ObjectId

class MongoDBManager:
    """MongoDB manager for waste detection reports."""

    def __init__(self, connection_string=None, database_name='waste_detection_db'):
        """
        Initialize MongoDB connection.

        Args:
            connection_string (str): MongoDB connection string
            database_name (str): Database name to use
        """
        # Use environment variable or default connection string
        if connection_string is None:
            connection_string = os.getenv(
                'MONGODB_URI',
                'mongodb://localhost:27017/waste_detection_db'
            )

        self.connection_string = connection_string
        self.database_name = database_name

        try:
            self.client = MongoClient(connection_string)
            self.db = self.client[database_name]

            # Test connection
            self.client.admin.command('ping')
            print(f"Connected to MongoDB: {database_name}")

        except Exception as e:
            print(f"Failed to connect to MongoDB: {e}")
            print("Using in-memory storage for development")
            self.client = None
            self.db = None

    def save_report(self, report_data):
        """
        Save a waste detection report to database.

        Args:
            report_data (dict): Report data including:
                - user_id: ID of the user who reported
                - image_url: URL/path to the image
                - prediction: AI prediction result
                - location: dict with lat and long
                - note: optional user note
                - status: report status (pending, resolved, etc.)

        Returns:
            str: Report ID if successful, None otherwise
        """
        if self.db is None:
            # Fallback to file-based storage
            return self._save_to_file(report_data)

        try:
            # Prepare report document
            report_doc = {
                'user_id': report_data['user_id'],
                'image_url': report_data['image_url'],
                'prediction': report_data['prediction'],
                'location': report_data['location'],
                'note': report_data.get('note', ''),
                'status': report_data.get('status', 'pending'),
                'confidence': report_data.get('confidence', 0.0),
                'created_at': datetime.now(),
                'updated_at': datetime.now()
            }

            # Insert into database
            result = self.db.reports.insert_one(report_doc)

            print(f"Report saved with ID: {result.inserted_id}")
            return str(result.inserted_id)

        except Exception as e:
            print(f"Error saving report: {e}")
            return None

    def get_report(self, report_id):
        """
        Get a specific report by ID.

        Args:
            report_id (str): Report ID

        Returns:
            dict: Report data or None if not found
        """
        if self.db is None:
            return self._get_from_file(report_id)

        try:
            report = self.db.reports.find_one({'_id': ObjectId(report_id)})
            if report:
                report['_id'] = str(report['_id'])
                return report
            return None

        except Exception as e:
            print(f"Error getting report: {e}")
            return None

    def get_reports_by_user(self, user_id, limit=50):
        """
        Get reports by a specific user.

        Args:
            user_id (str): User ID
            limit (int): Maximum number of reports to return

        Returns:
            list: List of report documents
        """
        if self.db is None:
            return []

        try:
            reports = list(self.db.reports.find(
                {'user_id': user_id}
            ).sort('created_at', -1).limit(limit))

            # Convert ObjectId to string
            for report in reports:
                report['_id'] = str(report['_id'])

            return reports

        except Exception as e:
            print(f"Error getting user reports: {e}")
            return []

    def get_all_reports(self, status_filter=None, limit=100):
        """
        Get all reports with optional status filter.

        Args:
            status_filter (str): Filter by status (optional)
            limit (int): Maximum number of reports to return

        Returns:
            list: List of report documents
        """
        if self.db is None:
            return []

        try:
            query = {}
            if status_filter:
                query['status'] = status_filter

            reports = list(self.db.reports.find(query)
                         .sort('created_at', -1).limit(limit))

            # Convert ObjectId to string
            for report in reports:
                report['_id'] = str(report['_id'])

            return reports

        except Exception as e:
            print(f"Error getting all reports: {e}")
            return []

    def update_report_status(self, report_id, new_status, updated_by=None):
        """
        Update the status of a report.

        Args:
            report_id (str): Report ID
            new_status (str): New status value
            updated_by (str): ID of user making the update

        Returns:
            bool: True if successful, False otherwise
        """
        if self.db is None:
            return False

        try:
            update_data = {
                'status': new_status,
                'updated_at': datetime.now()
            }

            if updated_by:
                update_data['updated_by'] = updated_by

            result = self.db.reports.update_one(
                {'_id': ObjectId(report_id)},
                {'$set': update_data}
            )

            return result.modified_count > 0

        except Exception as e:
            print(f"Error updating report status: {e}")
            return False

    def get_reports_by_location(self, lat, long, radius_km=5):
        """
        Get reports within a certain radius of a location.

        Args:
            lat (float): Latitude
            long (float): Longitude
            radius_km (float): Radius in kilometers

        Returns:
            list: List of nearby reports
        """
        if self.db is None:
            return []

        try:
            # Using MongoDB's 2dsphere index for geospatial queries
            # Note: This requires a 2dsphere index on the location field

            # For now, using a simple approach (you can implement proper geospatial later)
            reports = list(self.db.reports.find({
                'location.lat': {'$gte': lat - 0.05, '$lte': lat + 0.05},
                'location.long': {'$gte': long - 0.05, '$lte': long + 0.05}
            }).sort('created_at', -1).limit(50))

            # Convert ObjectId to string
            for report in reports:
                report['_id'] = str(report['_id'])

            return reports

        except Exception as e:
            print(f"Error getting reports by location: {e}")
            return []

    def get_statistics(self):
        """
        Get database statistics.

        Returns:
            dict: Statistics about reports
        """
        if self.db is None:
            return {'total_reports': 0, 'status_breakdown': {}}

        try:
            total_reports = self.db.reports.count_documents({})

            # Status breakdown
            status_counts = list(self.db.reports.aggregate([
                {'$group': {'_id': '$status', 'count': {'$sum': 1}}}
            ]))

            status_breakdown = {item['_id']: item['count'] for item in status_counts}

            return {
                'total_reports': total_reports,
                'status_breakdown': status_breakdown
            }

        except Exception as e:
            print(f"Error getting statistics: {e}")
            return {'total_reports': 0, 'status_breakdown': {}}

    def _save_to_file(self, report_data):
        """Fallback file-based storage when MongoDB is not available."""
        try:
            os.makedirs('data/reports', exist_ok=True)

            # Create a simple ID
            report_id = f"report_{int(datetime.now().timestamp())}"

            report_doc = {
                '_id': report_id,
                **report_data,
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }

            # Save to JSON file
            with open(f'data/reports/{report_id}.json', 'w') as f:
                json.dump(report_doc, f, indent=2, default=str)

            print(f"Report saved to file: {report_id}")
            return report_id

        except Exception as e:
            print(f"Error saving to file: {e}")
            return None

    def _get_from_file(self, report_id):
        """Fallback file-based retrieval."""
        try:
            file_path = f'data/reports/{report_id}.json'
            if os.path.exists(file_path):
                with open(file_path, 'r') as f:
                    return json.load(f)
            return None

        except Exception as e:
            print(f"Error reading from file: {e}")
            return None
