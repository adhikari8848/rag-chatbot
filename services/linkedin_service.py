import os
import logging
import requests
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

MOCK_DATA_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/ZRe59Y_NJyn3hZgnF1iFYA/linkedin-profile-data.json"

def extract_linkedin_profile(
    linkedin_profile_url: str, 
    api_key: Optional[str] = None, 
    mock: bool = False
) -> Dict[str, Any]:
    """Extract LinkedIn profile data using API or loads a premade JSON file."""
    try:
        if mock or not linkedin_profile_url:
            logger.info("Using mock data from a premade JSON file...")
            response = requests.get(MOCK_DATA_URL, timeout=30)
            response.raise_for_status()
            data = response.json()
        else:
            api_key = api_key or os.getenv("PROXYCURL_API_KEY")
            if not api_key:
                raise ValueError("PROXYCURL_API_KEY environment variable or parameter is required.")
            
            logger.info("Starting to extract the LinkedIn profile...")
            api_endpoint = "https://nubela.co/proxycurl/api/v2/linkedin"
            headers = {"Authorization": f"Bearer {api_key}"}
            params = {
                "url": linkedin_profile_url,
                "fallback_to_cache": "on-error",
                "use_cache": "if-present",
                "skills": "include",
                "inferred_salary": "include",
                "personal_email": "include",
                "personal_contact_number": "include"
            }
            response = requests.get(api_endpoint, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
        # Clean the data
        cleaned_data = {
            k: v for k, v in data.items()
            if v not in ([], "", None) and k not in ["people_also_viewed", "certifications"]
        }
        groups = cleaned_data.get("groups") or []
        for group_dict in groups:
            group_dict.pop("profile_pic_url", None)
            
        return cleaned_data
        
    except Exception as e:
        logger.error(f"Error in extract_linkedin_profile: {e}")
        raise
