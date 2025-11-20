"""Tests for PDF processor."""
import pytest
import os
import tempfile
from src.pdf_processor import PDFProcessor


class TestPDFProcessor:
    """Test cases for PDFProcessor."""
    
    def test_init(self):
        """Test PDFProcessor initialization."""
        processor = PDFProcessor()
        assert processor.supported_formats == ['.pdf']
    
    def test_chunk_text(self):
        """Test text chunking functionality."""
        processor = PDFProcessor()
        text = "A" * 2500  # Create text longer than chunk size
        
        chunks = processor.chunk_text(text, chunk_size=1000, overlap=200)
        
        assert len(chunks) > 0
        assert all("text" in chunk for chunk in chunks)
        assert all("start" in chunk for chunk in chunks)
        assert all("end" in chunk for chunk in chunks)
    
    def test_chunk_text_empty(self):
        """Test chunking empty text."""
        processor = PDFProcessor()
        chunks = processor.chunk_text("")
        assert chunks == []
    
    def test_chunk_text_small(self):
        """Test chunking text smaller than chunk size."""
        processor = PDFProcessor()
        text = "Short text"
        chunks = processor.chunk_text(text, chunk_size=1000)
        
        assert len(chunks) == 1
        assert chunks[0]["text"] == text

