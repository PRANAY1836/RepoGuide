export type Theme = 'light' | 'dark'

const STORAGE = 'repoguide.theme'

/** Light unless the user chose dark. */
export function savedTheme(): Theme {
  try {
    return localStorage.getItem(STORAGE) === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

export function applyTheme(theme: Theme): void {
  document.documentElement.classList.toggle('dark', theme === 'dark')
  try {
    localStorage.setItem(STORAGE, theme)
  } catch {
    /* blocked storage: the choice lasts until reload */
  }
}
