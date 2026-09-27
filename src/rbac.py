"""Role-Based Access Control (RBAC).

Defines roles and their permissions, falling back to simple key check if
not configured.

Roles:
- viewer: GET endpoints only (read-only)
- engineer: viewer + POST /api/feedback
- operator: engineer + POST /api/alerts/dispatch
- admin: all endpoints + user management
"""
import json
import os

import auth

ROLES = {
    "viewer": {
        "allowed_methods": ["GET"],
        "allowed_paths": []
    },
    "engineer": {
        "allowed_methods": ["GET"],
        "allowed_paths": ["/api/feedback"]
    },
    "operator": {
        "allowed_methods": ["GET"],
        "allowed_paths": ["/api/feedback", "/api/alerts/dispatch"]
    },
    "admin": {
        "allowed_methods": ["GET", "POST", "PUT", "DELETE"],
        "allowed_paths": ["*"]
    }
}

def _load_role_mapping():
    mapping_str = os.environ.get("SENTINEL_ROLES")
    if mapping_str:
        try:
            return json.loads(mapping_str)
        except json.JSONDecodeError:
            pass
    return None

def is_rbac_enabled():
    return _load_role_mapping() is not None

def get_role(api_key):
    """Returns role for a given key, or None if not found."""
    mapping = _load_role_mapping()
    if mapping and api_key:
        return mapping.get(api_key)
    return None

def check_permission(api_key, method, path):
    """Returns bool indicating if the key is authorized for the action."""
    mapping = _load_role_mapping()
    
    if not mapping:
        # Fallback to existing auth logic
        if not auth.enabled():
            return True
        return auth.check(api_key)
        
    if not api_key:
        return False
        
    role = mapping.get(api_key)
    if not role or role not in ROLES:
        return False
        
    role_def = ROLES[role]
    
    if "GET" in role_def["allowed_methods"] and method == "GET":
        return True
        
    if "*" in role_def["allowed_paths"]:
        return True
        
    if method == "POST" and path in role_def["allowed_paths"]:
        return True
        
    return False

def role_status():
    """Returns current RBAC configuration for /api/health."""
    mapping = _load_role_mapping()
    if mapping:
        return dict(enabled=True, roles_configured=len(mapping))
    return dict(enabled=False, fallback="simple_auth")
