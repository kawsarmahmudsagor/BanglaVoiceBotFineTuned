'use client';

import { Fragment, type ReactNode } from 'react';
import { Streamdown } from 'streamdown';
import { Bubble, BubbleContent } from '@/components/ui/bubble';
import { Marker, MarkerContent, MarkerIcon } from '@/components/ui/marker';
import { Message, MessageContent } from '@/components/ui/message';
import {
  MessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from '@/components/ui/message-scroller';
import type { AgentState } from '@/lib/voice-client/protocol';
import type { TranscriptItem } from '@/lib/voice-client/state';

interface CallTranscriptProps {
  agentState: AgentState;
  items: TranscriptItem[];
  /** Content pinned directly after an item (e.g. a search result, in the turn it belongs to). */
  renderAfterItem?: (item: TranscriptItem) => ReactNode;
  /** Content after every item, before the "thinking" marker (results with no item to sit under). */
  trailingContent?: ReactNode;
  className?: string;
}

/**
 * The call's transcript: the caller's and the agent's lines as they are said, plus a marker while the
 * agent thinks.
 */
export function CallTranscript({
  agentState,
  items,
  renderAfterItem,
  trailingContent,
  className,
}: CallTranscriptProps) {
  return (
    <MessageScrollerProvider autoScroll defaultScrollPosition="last-anchor">
      <MessageScroller className={className}>
        <MessageScrollerViewport>
          <MessageScrollerContent aria-busy={agentState === 'thinking'}>
            {items
              .filter((item) => item.text.trim() !== '')
              .map((item) => {
                const isUser = item.role === 'user';
                const afterContent = renderAfterItem?.(item);
                return (
                  <Fragment key={item.id}>
                    <MessageScrollerItem messageId={item.id}>
                      <Message align={isUser ? 'end' : 'start'}>
                        <MessageContent>
                          <Bubble
                            align={isUser ? 'end' : 'start'}
                            variant={isUser ? 'secondary' : 'ghost'}
                          >
                            <BubbleContent>
                              <Streamdown>{item.text}</Streamdown>
                            </BubbleContent>
                          </Bubble>
                        </MessageContent>
                      </Message>
                    </MessageScrollerItem>
                    {/* Results are tall: skip the scroller's content-visibility placeholder for them. */}
                    {afterContent && (
                      <MessageScrollerItem className="[content-visibility:visible]">
                        {afterContent}
                      </MessageScrollerItem>
                    )}
                  </Fragment>
                );
              })}

            {trailingContent && (
              <MessageScrollerItem className="[content-visibility:visible]">
                {trailingContent}
              </MessageScrollerItem>
            )}

            {agentState === 'thinking' && (
              <MessageScrollerItem>
                <Marker role="status">
                  <MarkerIcon>
                    <span
                      aria-hidden="true"
                      className="bg-muted-foreground inline-block size-3 animate-pulse rounded-full"
                    />
                  </MarkerIcon>
                  <MarkerContent className="shimmer">Thinking...</MarkerContent>
                </Marker>
              </MessageScrollerItem>
            )}
          </MessageScrollerContent>
        </MessageScrollerViewport>

        <MessageScrollerButton variant="outline" className="rounded-full" />
      </MessageScroller>
    </MessageScrollerProvider>
  );
}
