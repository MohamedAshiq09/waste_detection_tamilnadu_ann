import hashlib
import json
import os
from datetime import datetime, timedelta
import jwt

class MockAuth:
    """Mock authentication system for development and testing."""

    def __init__(self, secret_key='waste_detection_secret_key_2024'):
        """
        Initialize the mock authentication system.

        Args:
            secret_key (str): Secret key for JWT token generation
        """
        self.secret_key = secret_key
        self.users_db = {}  # In-memory user storage (for demo)
        self.tokens_db = {}  # In-memory token storage

        # Load existing users if file exists
        self._load_users()

    def _load_users(self):
        """Load users from file if it exists."""
        if os.path.exists('data/users.json'):
            try:
                with open('data/users.json', 'r') as f:
                    self.users_db = json.load(f)
            except:
                self.users_db = {}

    def _save_users(self):
        """Save users to file."""
        os.makedirs('data', exist_ok=True)
        with open('data/users.json', 'w') as f:
            json.dump(self.users_db, f, indent=2)

    def hash_password(self, password):
        """Hash password using SHA-256."""
        return hashlib.sha256(password.encode()).hexdigest()

    def register_user(self, email, password, name, role='citizen'):
        """
        Register a new user.

        Args:
            email (str): User email
            password (str): User password
            name (str): User full name
            role (str): User role ('citizen' or 'admin')

        Returns:
            dict: Registration result
        """
        # Check if user already exists
        if email in self.users_db:
            return {
                'success': False,
                'message': 'User already exists with this email'
            }

        # Create new user
        user = {
            'id': f"user_{len(self.users_db) + 1}",
            'email': email,
            'password': self.hash_password(password),
            'name': name,
            'role': role,
            'created_at': datetime.now().isoformat(),
            'is_active': True
        }

        self.users_db[email] = user
        self._save_users()

        return {
            'success': True,
            'message': 'User registered successfully',
            'user': {
                'id': user['id'],
                'email': user['email'],
                'name': user['name'],
                'role': user['role']
            }
        }

    def login_user(self, email, password):
        """
        Authenticate a user.

        Args:
            email (str): User email
            password (str): User password

        Returns:
            dict: Login result with JWT token
        """
        # Find user
        user = self.users_db.get(email)
        if not user:
            return {
                'success': False,
                'message': 'Invalid email or password'
            }

        # Check password
        if user['password'] != self.hash_password(password):
            return {
                'success': False,
                'message': 'Invalid email or password'
            }

        # Check if user is active
        if not user['is_active']:
            return {
                'success': False,
                'message': 'Account is disabled'
            }

        # Generate JWT token
        token_payload = {
            'user_id': user['id'],
            'email': user['email'],
            'role': user['role'],
            'name': user['name'],
            'exp': datetime.now() + timedelta(days=7)  # Token expires in 7 days
        }

        token = jwt.encode(token_payload, self.secret_key, algorithm='HS256')
        self.tokens_db[user['id']] = token

        return {
            'success': True,
            'message': 'Login successful',
            'token': token,
            'user': {
                'id': user['id'],
                'email': user['email'],
                'name': user['name'],
                'role': user['role']
            }
        }

    def verify_token(self, token):
        """
        Verify JWT token and return user info.

        Args:
            token (str): JWT token

        Returns:
            dict: User info or error
        """
        try:
            # Decode token
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])

            # Check if token exists in our database
            user_id = payload['user_id']
            if user_id not in self.tokens_db or self.tokens_db[user_id] != token:
                return {
                    'valid': False,
                    'message': 'Token not found or expired'
                }

            # Check if user still exists and is active
            user = None
            for email, user_data in self.users_db.items():
                if user_data['id'] == user_id and user_data['is_active']:
                    user = user_data
                    break

            if not user:
                return {
                    'valid': False,
                    'message': 'User not found or inactive'
                }

            return {
                'valid': True,
                'user': {
                    'id': user['id'],
                    'email': user['email'],
                    'name': user['name'],
                    'role': user['role']
                }
            }

        except jwt.ExpiredSignatureError:
            return {
                'valid': False,
                'message': 'Token has expired'
            }
        except jwt.InvalidTokenError:
            return {
                'valid': False,
                'message': 'Invalid token'
            }

    def logout_user(self, token):
        """
        Logout user by removing token.

        Args:
            token (str): JWT token

        Returns:
            dict: Logout result
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            user_id = payload['user_id']

            if user_id in self.tokens_db:
                del self.tokens_db[user_id]
                return {
                    'success': True,
                    'message': 'Logged out successfully'
                }

            return {
                'success': False,
                'message': 'Token not found'
            }

        except:
            return {
                'success': False,
                'message': 'Invalid token'
            }

    def get_user_by_id(self, user_id):
        """
        Get user information by ID.

        Args:
            user_id (str): User ID

        Returns:
            dict: User information or None
        """
        for user_data in self.users_db.values():
            if user_data['id'] == user_id and user_data['is_active']:
                return {
                    'id': user_data['id'],
                    'email': user_data['email'],
                    'name': user_data['name'],
                    'role': user_data['role'],
                    'created_at': user_data['created_at']
                }
        return None

    def create_demo_users(self):
        """Create some demo users for testing."""
        demo_users = [
            {
                'email': 'citizen@example.com',
                'password': 'citizen123',
                'name': 'Demo Citizen',
                'role': 'citizen'
            },
            {
                'email': 'admin@example.com',
                'password': 'admin123',
                'name': 'Demo Admin',
                'role': 'admin'
            },
            {
                'email': 'ashiq@example.com',
                'password': 'ashiq123',
                'name': 'Ashiq Citizen',
                'role': 'citizen'
            }
        ]

        for user_data in demo_users:
            if user_data['email'] not in self.users_db:
                self.register_user(**user_data)

        print("Demo users created successfully!")

# Example usage
if __name__ == '__main__':
    auth = MockAuth()

    # Create demo users
    auth.create_demo_users()

    # Test login
    result = auth.login_user('citizen@example.com', 'citizen123')
    if result['success']:
        print(f"Login successful! Token: {result['token'][:20]}...")

        # Test token verification
        verify_result = auth.verify_token(result['token'])
        if verify_result['valid']:
            print(f"Token verified! User: {verify_result['user']['name']}")

    # Test with your specific user
    result2 = auth.login_user('ashiq@example.com', 'ashiq123')
    if result2['success']:
        print(f"Ashiq login successful! Token: {result2['token'][:20]}...")
