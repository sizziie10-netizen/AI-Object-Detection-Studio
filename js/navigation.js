/**
 * AI Object Detection Studio — View & Responsive Sidebar Navigation
 */

const VIEW_TITLES = {
  dashboard: 'Dashboard Overview',
  'image-detection': 'Image Detection',
  'live-camera': 'Live Camera Monitor',
  history: 'Detection History'
};

export function initNavigation({ onViewChange }) {
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('sidebar-backdrop');
  const menuBtn = document.getElementById('mobile-menu-btn');
  const navButtons = document.querySelectorAll('[data-nav-target]');
  const viewPanels = document.querySelectorAll('[data-view-panel]');
  const topbarViewName = document.getElementById('topbar-view-name');

  function closeMobileDrawer() {
    if (sidebar) sidebar.classList.remove('is-open');
    if (backdrop) backdrop.classList.remove('is-open');
    if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');
  }

  function openMobileDrawer() {
    if (sidebar) sidebar.classList.add('is-open');
    if (backdrop) backdrop.classList.add('is-open');
    if (menuBtn) menuBtn.setAttribute('aria-expanded', 'true');
  }

  function navigateTo(viewId) {
    navButtons.forEach((btn) => {
      const active = btn.dataset.navTarget === viewId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-current', active ? 'page' : 'false');
    });

    viewPanels.forEach((panel) => {
      panel.classList.toggle('is-active', panel.dataset.viewPanel === viewId);
    });

    if (topbarViewName) {
      topbarViewName.textContent = VIEW_TITLES[viewId] || 'Dashboard';
    }

    closeMobileDrawer();
    if (onViewChange) onViewChange(viewId);
  }

  navButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      navigateTo(btn.dataset.navTarget);
    });
  });

  if (menuBtn) {
    menuBtn.addEventListener('click', () => {
      const isOpen = sidebar && sidebar.classList.contains('is-open');
      if (isOpen) closeMobileDrawer();
      else openMobileDrawer();
    });
  }

  if (backdrop) {
    backdrop.addEventListener('click', closeMobileDrawer);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeMobileDrawer();
    }
  });

  return { navigateTo };
}
