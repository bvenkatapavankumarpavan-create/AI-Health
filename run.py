"""
Author: Patan Musthakheem
Date & Time: 20-03-2025 03:14 Am
"""

from app import create_app

import os

app = create_app()
app.config['SECRET_KEY'] =  os.urandom(32)
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=3000)