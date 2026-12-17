#!/usr/bin/env python
"""Django website only; never starts or stops the V6 model server."""
import os
import sys

if __name__ == '__main__':
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'scu_site.settings')
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)
