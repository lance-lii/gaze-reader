// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest';
import { HelpDialog } from './helpDialog';

describe('HelpDialog', () => {
  afterEach(() => document.body.replaceChildren());

  it('shows each section once (regression: "Head gestures" was there twice)', () => {
    const help = new HelpDialog();
    help.mount(document.body);
    help.open();
    const headings = [...document.querySelectorAll('.gr-help__heading')].map((h) => h.textContent!.trim());
    expect(headings).toEqual(['Keyboard shortcuts', 'Head gestures', 'The status pill', 'Tips for good tracking']);
    help.destroy();
  });
});
