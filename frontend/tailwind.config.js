// Spacing, radius and type come from the Stitch design system. Color values for the
// light (default) and dark themes live as CSS variables in src/index.css.
const colorNames = [
  'surface',
  'on-surface',
  'surface-panel',
  'on-surface-panel',
  'surface-card',
  'on-surface-card',
  'surface-hover',
  'on-surface-muted',
  'on-surface-subtle',
  'outline',
  'outline-strong',
  'primary',
  'primary-hover',
  'on-primary',
  'primary-tint',
  'on-primary-tint',
  'primary-border',
  'grounded',
  'on-grounded',
  'grounded-border',
  'grounded-dot',
  'warning',
  'on-warning',
  'warning-border',
  'error',
  'on-error',
  'overlay',
  'code-surface',
  'code-border',
  'code-keyword',
  'code-string',
  'code-comment',
  'code-type',
]
const colors = Object.fromEntries(
  colorNames.map((name) => [name, `rgb(var(--${name}) / <alpha-value>)`]),
)

const type = (size, lineHeight, fontWeight, letterSpacing = '0px') => [
  size,
  { lineHeight, fontWeight, letterSpacing },
]

/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors,
      borderRadius: {
        xs: '4px',
        sm: '6px',
        DEFAULT: '8px',
        md: '8px',
        lg: '10px',
        full: '9999px',
      },
      spacing: {
        'gutter-xs': '4px',
        'gutter-sm': '8px',
        'gutter-md': '12px',
        'gutter-lg': '16px',
        'gutter-xl': '24px',
        'panel-pad': '16px',
        'card-pad': '12px',
      },
      fontFamily: {
        title: ['Inter', 'sans-serif'],
        body: ['Inter', 'sans-serif'],
        label: ['Inter', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      fontSize: {
        'title-lg': type('18px', '24px', '600', '-0.2px'),
        'title-md': type('15px', '22px', '600', '-0.1px'),
        'title-sm': type('13px', '18px', '600'),
        'body-md': type('14px', '22px', '400'),
        'body-sm': type('13px', '20px', '400'),
        'label-md': type('12px', '16px', '500'),
        'label-sm': type('11px', '14px', '500', '0.2px'),
        'mono-md': type('13px', '20px', '400'),
        'mono-sm': type('12px', '18px', '400'),
        'mono-xs': type('11px', '16px', '500'),
      },
      boxShadow: { composer: '0 1px 2px rgba(0,0,0,0.04)' },
      transitionDuration: { 'state-change': '100ms', 'surface-enter': '150ms' },
      transitionTimingFunction: {
        'state-change': 'ease-out',
        'surface-enter': 'cubic-bezier(0.2, 0, 0, 1)',
      },
    },
  },
  plugins: [],
}
