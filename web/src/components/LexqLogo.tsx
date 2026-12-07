import React from 'react';

export const LexqLogo: React.FC<{ className?: string }> = ({ className = 'w-6 h-6' }) => (
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" className={className} aria-hidden="true">
    <path fill="currentColor" d="M 10 10 H 22 V 42 H 38 V 54 H 10 Z" />
    <path fill="currentColor" fillOpacity="0.45" d="M 30 10 H 54 V 38 L 58 42 L 50 50 L 46 46 H 30 V 34 H 42 V 22 H 30 Z" />
  </svg>
);
