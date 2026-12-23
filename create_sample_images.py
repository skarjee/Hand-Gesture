"""
Generate sample placeholder images for gesture recognition.
You can replace these with your own custom images later.
"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

def create_gesture_image(text, color, filename):
    """Create a simple colored image with text."""
    # Create a 400x400 image
    img = Image.new('RGB', (400, 400), color)
    draw = ImageDraw.Draw(img)
    
    # Try to use a nice font, fallback to default if not available
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 36)
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 36)
        except:
            font = ImageFont.load_default()
    
    # Get text dimensions
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Center the text
    text_x = (400 - text_width) // 2
    text_y = (400 - text_height) // 2
    
    # Add black outline
    for dx in [-2, -1, 0, 1, 2]:
        for dy in [-2, -1, 0, 1, 2]:
            if dx != 0 or dy != 0:
                draw.text((text_x + dx, text_y + dy), text, font=font, fill=(0, 0, 0))
    
    # Add white text on top
    draw.text((text_x, text_y), text, font=font, fill=(255, 255, 255))
    
    # Save the image
    assets_dir = Path(__file__).parent / "assets"
    img.save(assets_dir / filename)
    print(f"Created {filename}")

def main():
    """Generate all gesture placeholder images."""
    gestures = {
        "thumbs_up.png": ("THUMBS UP!", (50, 200, 50)),      # Green
        "peace.png": ("PEACE!", (200, 100, 200)),             # Purple
        "fist.png": ("FIST!", (50, 50, 200)),                 # Red
        "open_palm.png": ("OPEN PALM!", (200, 200, 50)),      # Yellow
        "rock_on.png": ("ROCK ON!", (200, 50, 200)),          # Magenta
        "ok.png": ("OK!", (100, 200, 200)),                   # Cyan
        "pointer.png": ("Aha!", (255, 165, 0)),                # Orange
        "unknown.png": ("UNKNOWN", (128, 128, 128)),          # Gray
    }
    
    for filename, (text, color) in gestures.items():
        create_gesture_image(text, color, filename)
    
    print("\nAll sample images created successfully!")
    print("You can replace these with your own custom images in the 'assets' directory.")

if __name__ == "__main__":
    main()
