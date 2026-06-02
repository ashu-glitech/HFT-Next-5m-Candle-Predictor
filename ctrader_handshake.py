import webbrowser

# ==========================================================
# 🏛️ CTRADER OPEN API: THE HANDSHAKE (OAUTH2)
# This script generates your unique Link to authorize 'Windflux'.
# ==========================================================

CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmIRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
REDIRECT_URI = "http://localhost:8080" # Must match cTrader Panel

def generate_handshake_link():
    base_url = "https://openapi.ctrader.com/apps/auth"
    # Scopes: accounts i.e. trade/view access
    scope = "accounts" 
    
    auth_url = f"{base_url}?client_id={CLIENT_ID}&redirect_uri={REDIRECT_URI}&scope={scope}"
    
    print("\n" + "="*50)
    print("🚀 CTRADER INSTITUTIONAL HANDSHAKE")
    print("="*50)
    print(f"\n1. Click the link below to login to cTrader ID.")
    print(f"2. Authorize the 'Windflux' application.")
    print(f"3. After authorizing, you will be redirected to localhost.")
    print(f"4. Copy the 'code' parameter from the URL in your browser.")
    print("\nLINK:")
    print(auth_url)
    print("="*50)
    
    # Auto-open in browser
    webbrowser.open(auth_url)

if __name__ == "__main__":
    generate_handshake_link()
