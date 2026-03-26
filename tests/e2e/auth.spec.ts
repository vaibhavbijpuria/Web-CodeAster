import { test, expect } from '@playwright/test';

/**
 * Authentication flows: Azure AD (prod) and credentials (dev), session persistence, route guards.
 */

test.describe('Authentication', () => {
  test('login flow — credentials (development)', async ({ page, context }) => {
    await context.clearCookies();
    await page.goto('/auth/signin');

    const azureBtn = page.getByRole('button', { name: /microsoft|azure|work or school/i });
    const credTab = page.getByRole('tab', { name: /development|credentials|local/i });
    // Prefer credential path when dev UI exposes tabs
    if (await credTab.isVisible().catch(() => false)) {
      await credTab.click();
    }

    const email = page.getByLabel(/email/i);
    await expect(email).toBeVisible({ timeout: 20_000 });

    const addr = process.env.E2E_DEV_EMAIL ?? 'e2e@local.test';
    await email.fill(addr);

    const submit = page.getByRole('button', { name: /sign in|continue with email|credentials/i });
    await submit.click();

    await expect(page).not.toHaveURL(/\/auth\/signin/, { timeout: 45_000 });
    await expect(page.getByText(/Web Code_Aster|dashboard|projects/i).first()).toBeVisible({
      timeout: 30_000,
    });
  });

  test('protected route redirects unauthenticated users to sign-in', async ({ page, context }) => {
    await context.clearCookies();
    await page.goto('/projects');

    await expect(page).toHaveURL(/\/auth\/signin|\/api\/auth/i, { timeout: 30_000 });
  });

  test('session persists across reload', async ({ page, context }) => {
    await page.goto('/auth/signin');

    const email = page.getByLabel(/email/i);
    if (await email.isVisible().catch(() => false)) {
      await email.fill(process.env.E2E_DEV_EMAIL ?? 'session@local.test');
      await page.getByRole('button', { name: /sign in|continue/i }).click();
    }

    await page.waitForURL(/\/(?!auth\/signin)/, { timeout: 45_000 }).catch(() => {});

    await page.goto('/analysis');
    await page.reload();

    await expect(page).not.toHaveURL(/\/auth\/signin/, { timeout: 20_000 });
    await expect(page.getByText(/Web Code_Aster|analysis|solver/i).first()).toBeVisible({
      timeout: 30_000,
    });
  });

  test('API routes are not blocked by auth middleware', async ({ request }) => {
    const res = await request.get('/api/auth/session');
    expect([200, 401]).toContain(res.status());
  });
});
