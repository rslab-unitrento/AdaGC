'''
    require: pip install PyQt5
'''
import sys
import os
import random
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QGridLayout,
                             QScrollArea, QMessageBox, QFileDialog)
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap, QFont
import json

class ImageAnnotator(QMainWindow):
    def __init__(self):
        super().__init__()
        self.all_classes = [
                                'airplane', 'bare-soil', 'buildings', 'cars', 
                                'chaparral', 'court', 'dock', 'field', 
                                'pavement', 'sand', 'sea', 'grass', 
                                'ship', 'tanks', 'trees', 'water',
                            ]
        self.current_image_path = None
        self.image_files = []
        self.current_image_index = -1
        self.annotations = {}
        self.batch_size = 4
        self.current_cycle_shown = []  # Track shown categories in current cycle
        self.multi_label_data = {}  # Store multi-label information {filename: [allowed_classes]}
        self.has_multi_label = False  # Flag indicating if multi-label CSV is loaded
        
        self.init_ui()
        # self.load_config()
        
    def init_ui(self):
        self.setWindowTitle("Image Classification Annotation Tool")
        self.setGeometry(100, 100, 1200, 800)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # Image display area
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet("border: 2px solid gray; background-color: #f0f0f0;")
        self.image_label.setText("Please load an image folder")
        
        # Image navigation buttons
        nav_layout = QHBoxLayout()
        self.prev_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")
        self.prev_btn.clicked.connect(self.previous_image)
        self.next_btn.clicked.connect(self.next_image)
        
        nav_layout.addWidget(self.prev_btn)
        nav_layout.addWidget(self.next_btn)
        nav_layout.addStretch()
        
        # Current image info
        self.image_info_label = QLabel("No image loaded")
        nav_layout.addWidget(self.image_info_label)
        
        # Category buttons area
        self.classes_scroll = QScrollArea()
        self.classes_widget = QWidget()
        self.classes_layout = QGridLayout(self.classes_widget)
        self.classes_scroll.setWidget(self.classes_widget)
        self.classes_scroll.setWidgetResizable(True)
        self.classes_scroll.setMinimumHeight(150)
        
        # Control buttons
        control_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load Image Folder")
        self.skip_btn = QPushButton("Skip This Image")
        self.next_batch_btn = QPushButton("Next Batch of Categories")
        self.save_btn = QPushButton("Save Annotations")
        
        self.load_btn.clicked.connect(self.load_image_folder)
        self.skip_btn.clicked.connect(self.skip_image)
        self.next_batch_btn.clicked.connect(self.show_next_batch)
        self.save_btn.clicked.connect(self.save_annotations)
        
        control_layout.addWidget(self.load_btn)
        control_layout.addWidget(self.skip_btn)
        control_layout.addWidget(self.next_batch_btn)
        control_layout.addWidget(self.save_btn)
        
        # Add to main layout
        layout.addWidget(self.image_label)
        layout.addLayout(nav_layout)
        layout.addWidget(self.classes_scroll)
        layout.addLayout(control_layout)
        
        # Initialize category buttons
        self.class_buttons = []
        self.current_batch = []
        self.update_class_buttons()
        
    # def load_config(self):
    #     """Load configuration file"""
    #     try:
    #         if os.path.exists("config.json"):
    #             with open("config.json", "r", encoding="utf-8") as f:
    #                 config = json.load(f)
    #                 self.all_classes = config.get("classes", self.all_classes)
    #     except Exception as e:
    #         print(f"Failed to load config: {e}")
    
    # def save_config(self):
    #     """Save configuration"""
    #     try:
    #         config = {"classes": self.all_classes}
    #         with open("config.json", "w", encoding="utf-8") as f:
    #             json.dump(config, f, ensure_ascii=False, indent=2)
    #     except Exception as e:
    #         print(f"Failed to save config: {e}")
    
    def load_image_folder(self):
        """Load image folder with optional multi-label CSV"""
        folder_path = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder_path:
            # Ask if user wants to import multi-label CSV
            reply = QMessageBox.question(
                self, "Multi-label CSV", 
                "Do you want to import a multi-label CSV file?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
            )
            
            if reply == QMessageBox.Cancel:
                return
            
            if reply == QMessageBox.Yes:
                csv_path, _ = QFileDialog.getOpenFileName(
                    self, "Select Multi-label CSV File", folder_path, "CSV Files (*.csv)"
                )
                if csv_path:
                    success = self.load_multi_label_csv(csv_path)
                    if not success:
                        QMessageBox.warning(self, "Warning", "Failed to load multi-label CSV. Continuing without multi-label validation.")
                        self.has_multi_label = False
                else:
                    self.has_multi_label = False
            else:
                self.has_multi_label = False
            
            # Load image files
            self.image_files = []
            valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff']
            
            for file in os.listdir(folder_path):
                if any(file.lower().endswith(ext) for ext in valid_extensions):
                    self.image_files.append(os.path.join(folder_path, file))
            
            if self.image_files:
                self.current_image_index = 0
                self.load_current_image()
                status_msg = f"Loaded {len(self.image_files)} images"
                if self.has_multi_label:
                    status_msg += " with multi-label validation"
                QMessageBox.information(self, "Success", status_msg)
            else:
                QMessageBox.warning(self, "Error", "No supported image files found in the folder")
    
    def load_multi_label_csv(self, csv_path):
        """Load multi-label CSV file and validate format"""
        try:
            import pandas as pd
            
            # Read CSV file
            df = pd.read_csv(csv_path)
            
            # Validate header
            if df.columns[0] != 'IMAGE\\LABEL':
                QMessageBox.warning(self, "Format Error", "CSV header should start with 'IMAGE\\LABEL'")
                return False
            
            # Get class names from header (excluding first column)
            csv_classes = list(df.columns[1:])
            
            # Validate classes match with self.all_classes
            if set(csv_classes) != set(self.all_classes):
                QMessageBox.warning(self, "Class Mismatch", 
                                "CSV classes do not match with predefined classes. Continuing with available classes.")
            
            # Process each row
            self.multi_label_data = {}
            for _, row in df.iterrows():
                filename = str(row.iloc[0])  # First column is filename without extension
                labels = row.iloc[1:].tolist()  # Rest are label indicators
                
                # Convert to allowed classes
                allowed_classes = []
                for i, label in enumerate(labels):
                    if label == 1 and i < len(csv_classes):
                        allowed_classes.append(csv_classes[i])
                
                self.multi_label_data[filename] = allowed_classes
            
            self.has_multi_label = True
            QMessageBox.information(self, "Success", f"Loaded multi-label data for {len(self.multi_label_data)} images")
            return True
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load CSV: {str(e)}")
            return False
        
    def load_current_image(self):
        """Load current image"""
        if 0 <= self.current_image_index < len(self.image_files):
            self.current_image_path = self.image_files[self.current_image_index]
            pixmap = QPixmap(self.current_image_path)
            
            if not pixmap.isNull():
                # Scale image to fit display area
                scaled_pixmap = pixmap.scaled(800, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.image_label.setPixmap(scaled_pixmap)
                
                # Update info label
                self.image_info_label.setText(
                    f"Image {self.current_image_index + 1}/{len(self.image_files)}: "
                    f"{os.path.basename(self.current_image_path)}"
                )
                
                # Reset category selection for new image
                self.current_batch = []
                self.current_cycle_shown = []  # Reset cycle for new image
                self.show_next_batch()
                
                # Check if already annotated (using basename as key)
                basename = os.path.basename(self.current_image_path)
                if basename in self.annotations:
                    self.highlight_annotated_class(self.annotations[basename])
            else:
                self.image_label.setText("Failed to load image")
                self.image_info_label.setText("Image loading failed")
    
    def highlight_annotated_class(self, class_name):
        """Highlight annotated class"""
        for button in self.class_buttons:
            if button.text() == class_name:
                button.setStyleSheet("background-color: #90EE90; font-weight: bold;")
            else:
                button.setStyleSheet("")

    def show_next_batch(self):
        """Show next batch of random categories without duplicates"""
        # Get all categories that haven't been shown in current cycle
        available_classes = [cls for cls in self.all_classes if cls not in self.current_cycle_shown]
        
        # If no more categories available in current cycle
        if not available_classes:
            # Show completion message if this is not the first cycle
            if self.current_cycle_shown:
                QMessageBox.information(self, "Cycle Complete", 
                                    "You have viewed all available categories. Starting new cycle with fresh random selection.")
            
            # Reset for new cycle
            available_classes = self.all_classes.copy()
            self.current_cycle_shown = []
        
        # Determine how many categories to show in this batch
        batch_size = min(self.batch_size, len(available_classes))
        
        # Select random categories from available ones
        new_batch = random.sample(available_classes, batch_size)
        
        # Update tracking
        self.current_cycle_shown.extend(new_batch)
        self.current_batch = new_batch
        
        self.update_class_buttons()

    # def show_next_batch(self):
    #     """Show next batch of random categories without duplicates, considering multi-label constraints"""
    #     # Get current image basename without extension for multi-label lookup
    #     current_basename = None
    #     if self.current_image_path and self.has_multi_label:
    #         basename = os.path.basename(self.current_image_path)
    #         current_basename = os.path.splitext(basename)[0]
        
    #     # Get available classes considering multi-label constraints
    #     if self.has_multi_label and current_basename and current_basename in self.multi_label_data:
    #         # Only show classes that are allowed for this image
    #         available_classes = [cls for cls in self.multi_label_data[current_basename] 
    #                         if cls not in self.current_cycle_shown]
            
    #         # If no allowed classes available in current cycle
    #         if not available_classes:
    #             QMessageBox.information(self, "Cycle Complete", 
    #                                 "You have viewed all allowed categories for this image.")
    #             available_classes = self.multi_label_data[current_basename].copy()
    #             self.current_cycle_shown = []
    #     else:
    #         # Normal behavior without multi-label constraints
    #         available_classes = [cls for cls in self.all_classes if cls not in self.current_cycle_shown]
            
    #         # If no more categories available in current cycle
    #         if not available_classes:
    #             if self.current_cycle_shown:
    #                 QMessageBox.information(self, "Cycle Complete", 
    #                                     "You have viewed all available categories. Starting new cycle.")
    #             available_classes = self.all_classes.copy()
    #             self.current_cycle_shown = []
        
    #     # Determine how many categories to show in this batch
    #     batch_size = min(self.batch_size, len(available_classes))
        
    #     # Select random categories from available ones
    #     new_batch = random.sample(available_classes, batch_size)
        
    #     # Update tracking
    #     self.current_cycle_shown.extend(new_batch)
    #     self.current_batch = new_batch
        
    #     self.update_class_buttons()
    
    def update_class_buttons(self):
        """Update category buttons display"""
        # Clear existing buttons
        for button in self.class_buttons:
            button.deleteLater()
        self.class_buttons.clear()
        
        # Create new category buttons
        row, col = 0, 0
        max_cols = 2
        
        for class_name in self.current_batch:
            button = QPushButton(class_name)
            button.setMinimumHeight(50)
            button.setFont(QFont("Arial", 12))
            button.clicked.connect(lambda checked, cls=class_name: self.select_class(cls))
            
            self.classes_layout.addWidget(button, row, col)
            self.class_buttons.append(button)
            
            col += 1
            if col >= max_cols:
                col = 0
                row += 1
        
        # Disable next batch button if no more categories available
        if len(set(self.all_classes) - set(self.current_batch)) == 0:
            self.next_batch_btn.setEnabled(False)
        else:
            self.next_batch_btn.setEnabled(True)
    
    # def select_class(self, class_name):
    #     """Select category"""
    #     if self.current_image_path:
    #         # Use basename as key instead of full path
    #         basename = os.path.basename(self.current_image_path)
    #         self.annotations[basename] = class_name
    #         self.highlight_annotated_class(class_name)
            
    #         # Automatically move to next image
    #         self.next_image()
    
    def select_class(self, class_name):
        """Select category with multi-label validation"""
        if self.current_image_path:
            basename = os.path.basename(self.current_image_path)
            filename_without_ext = os.path.splitext(basename)[0]  # Remove extension
            
            # Multi-label validation
            if self.has_multi_label:
                if filename_without_ext in self.multi_label_data:
                    allowed_classes = self.multi_label_data[filename_without_ext]
                    if class_name not in allowed_classes:
                        QMessageBox.warning(
                            self, "Invalid Selection",
                            f"Selected class '{class_name}' is not in the allowed classes for this image.\n"
                            f"Allowed classes: {', '.join(allowed_classes)}\n"
                            "Please select a valid class."
                        )
                        return  # Stop here, don't proceed to next image
                else:
                    QMessageBox.warning(
                        self, "No Multi-label Data",
                        f"No multi-label information found for image: {basename}\n"
                        "Annotation saved without validation."
                    )
            
            # If validation passed or no multi-label data, save annotation
            self.annotations[basename] = class_name
            self.highlight_annotated_class(class_name)
            
            # Automatically move to next image
            self.next_image()
    
    def skip_image(self):
        """Skip current image"""
        self.next_image()
    
    def next_image(self):
        """Next image"""
        if self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.load_current_image()
        else:
            QMessageBox.information(self, "Complete", "This is the last image")
    
    def previous_image(self):
        """Previous image"""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self.load_current_image()
    
    def save_annotations(self):
        """Save annotation results"""
        if not self.annotations:
            QMessageBox.warning(self, "Warning", "No annotation data to save")
            return
        
        # Suggest default filename based on folder name, but let user choose location
        default_filename = "annotations.json"
        if self.image_files:
            folder_path = os.path.dirname(self.image_files[0])
            folder_name = os.path.basename(folder_path)
            default_filename = f"{folder_name}_annotations.json"
        
        # Let user choose where to save the annotation file
        file_path, _ = QFileDialog.getSaveFileName(
            self, 
            "Save Annotation File", 
            default_filename,  # Default suggested filename
            "JSON Files (*.json)"
        )
        
        if file_path:
            try:
                # Prepare save data, using basename as key
                save_data = {
                    "classes": self.all_classes,
                    "annotations": {}
                }
                
                # Convert full path to basename as key
                for full_path, class_name in self.annotations.items():
                    basename = os.path.basename(full_path)
                    save_data["annotations"][basename] = class_name
                
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump(save_data, f, ensure_ascii=False, indent=2)
                
                # self.save_config()  # Save configuration
                QMessageBox.information(self, "Success", f"Annotations saved to: {file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Save failed: {str(e)}")
    
    def closeEvent(self, event):
        """Confirmation before closing"""
        if self.annotations:
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "You have unsaved annotation data. Are you sure you want to exit?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )
            
            if reply == QMessageBox.Save:
                self.save_annotations()
                event.accept()
            elif reply == QMessageBox.Discard:
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Image Classification Annotation Tool")

    window = ImageAnnotator()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()